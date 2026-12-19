// Expanded back faces after deformation, adapted from Three.js r187
// 7e89746a687bb88271253698fa108b1dd59825d0 examples/jsm/effects/OutlineEffect.js.
// Copyright © 2010-2026 three.js authors. MIT, see stages/post/smaa/LICENSE-three.txt.
// Use the projection differential in physical output pixels. Preserve z,w.
@group(3) @binding(20) var<storage,read> outline_words:array<u32>;
struct OutlineInk { color:vec3<f32>,width:f32,limits:vec2<f32>, }
@group(3) @binding(21) var<uniform> ink:OutlineInk;
// A u32-addressed table needs at most 32 halvings. A directory miss
// or invalid stream emits a dummy vertex, never a different mesh's ink.
const OUTLINE_SEARCH_STEPS:u32=32u;
const OUTLINE_DIRECTORY_STRIDE:u32=6u;
struct OutlineStream {start:u32,vertices:u32,end:u32,indices:u32,deforming:bool,}
fn outline_stream(mesh:u32)->OutlineStream{
 let size=arrayLength(&outline_words);
 var lo=0u;
 var hi=outline_words[0];
 if hi>(size-1u)/OUTLINE_DIRECTORY_STRIDE {return OutlineStream();}
 for(var step=0u;step<OUTLINE_SEARCH_STEPS;step++){
  if lo>=hi {break;}
  let mid=lo+(hi-lo)/2u;
  let at=1u+mid*OUTLINE_DIRECTORY_STRIDE;
  let key=outline_words[at];
  if key==mesh {
   let start=outline_words[at+1u];
   let count=outline_words[at+2u];
   let end=outline_words[at+3u];
   if start<1u+OUTLINE_DIRECTORY_STRIDE*outline_words[0] || end>size || end<=start || count>end-start {break;}
   let kind=outline_words[at+5u];
   if kind>1u || (kind==1u && !deformed_vertices) {break;}
   return OutlineStream(start,count,end,outline_words[at+4u],kind==1u);
  }
  if key<mesh {lo=mid+1u;}else{hi=mid;}
 }
 return OutlineStream();
}
fn outline_scaled_edge(e:vec3<f32>)->vec3<f32>{
 let s=max(abs(e.x),max(abs(e.y),abs(e.z)));
 let bits=bitcast<u32>(s);
 if bits==0u || (bits&0x7f800000u)==0x7f800000u {return vec3(0.);}
 var v=e;
 var exp=i32((bits>>23u)&0xffu);
 if exp==0 {
  v=ldexp(v,vec3(64));
  let ls=max(abs(v.x),max(abs(v.y),abs(v.z)));
  let lbits=bitcast<u32>(ls);
  if lbits==0u || (lbits&0x7f800000u)==0x7f800000u {return vec3(0.);}
  exp=i32((lbits>>23u)&0xffu);
 }
 // Shift exponent to [2, 4) with shift in [-126, 127], inside WGSL's
 // exact ldexp range, so cross/dot/length never overflow or underflow.
 return ldexp(v,vec3(128-exp));
}
struct ExpF { m:f32,e:i32, }
fn expf_norm(v:f32,e:i32)->ExpF{
 let bits=bitcast<u32>(abs(v));
 if bits==0u || (bits&0x7f800000u)==0x7f800000u {return ExpF(0.,0);}
 var x=v;
 var ex=i32((bits>>23u)&0xffu);
 var shift=0;
 if ex==0 {
  x=ldexp(x,64);
  let lbits=bitcast<u32>(abs(x));
  if lbits==0u || (lbits&0x7f800000u)==0x7f800000u {return ExpF(0.,0);}
  ex=i32((lbits>>23u)&0xffu);
  shift=64;
 }
 // Normalize |m| into [2, 4) with shift in [-126, 127] and signed i32 exponent.
 return ExpF(ldexp(x,128-ex),e+(ex-128)-shift);
}
fn expf_from(v:f32)->ExpF{return expf_norm(v,0);}
fn outline_ldexp_f32(v:f32,e:i32)->f32{
 if e<=-150 {return 0.;}
 if e<-126 {return ldexp(ldexp(v,-64),e+64);}
 return ldexp(v,e);
}
fn expf_mul(a:ExpF,b:ExpF)->ExpF{
 if a.m==0. || b.m==0. {return ExpF(0.,0);}
 return expf_norm(a.m*b.m,a.e+b.e);
}
fn expf_add(a:ExpF,b:ExpF)->ExpF{
 if a.m==0. {return b;}
 if b.m==0. {return a;}
 if a.e>=b.e {
  return expf_norm(a.m+outline_ldexp_f32(b.m,b.e-a.e),a.e);
 }
 return expf_norm(b.m+outline_ldexp_f32(a.m,a.e-b.e),b.e);
}
fn expf_sub(a:ExpF,b:ExpF)->ExpF{return expf_add(a,ExpF(-b.m,b.e));}
fn expf_add3(a_in:ExpF,b_in:ExpF,c_in:ExpF)->ExpF{
 var a=a_in;
 var b=b_in;
 var c=c_in;
 if a.m==0. {return expf_add(b,c);}
 if b.m==0. {return expf_add(a,c);}
 if c.m==0. {return expf_add(a,b);}
 // Sum the two largest-exponent terms first so equal-magnitude cancellation
 // preserves a smaller third term.
 if b.e<c.e {let t=b;b=c;c=t;}
 if a.e<b.e {let t=a;a=b;b=t;}
 if b.e<c.e {let t=b;b=c;c=t;}
 return expf_add(expf_add(a,b),c);
}
struct Df { hi:f32,lo:f32, }
struct Df3 { x:Df,y:Df,z:Df, }
fn df_two_sum(a:f32,b:f32)->Df{
 let s=a+b;
 let v=s-a;
 return Df(s,(a-(s-v))+(b-v));
}
fn df_two_diff(a:f32,b:f32)->Df{
 let s=a-b;
 let v=s-a;
 return Df(s,(a-(s-v))-(b+v));
}
fn df_add(a:Df,b:Df)->Df{
 let s=df_two_sum(a.hi,b.hi);
 let t=df_two_sum(a.lo,b.lo);
 let c=df_two_sum(s.hi,s.lo+t.hi);
 return df_two_sum(c.hi,c.lo+t.lo);
}
fn df_sub(a:Df,b:Df)->Df{return df_add(a,Df(-b.hi,-b.lo));}
fn df_split(a:f32)->Df{
 let c=4097.*a;
 let hi=c-(c-a);
 return Df(hi,a-hi);
}
fn df_two_prod(a:f32,b:f32)->Df{
 let p=a*b;
 let sa=df_split(a);
 let sb=df_split(b);
 let err=((sa.hi*sb.hi-p)+sa.hi*sb.lo+sa.lo*sb.hi)+sa.lo*sb.lo;
 return Df(p,err);
}
fn df_mul(a:Df,b:Df)->Df{
 let p=df_two_prod(a.hi,b.hi);
 let t=(a.hi*b.lo+a.lo*b.hi)+a.lo*b.lo;
 return df_two_sum(p.hi,p.lo+t);
}
fn df_mul_f32(a:Df,b:f32)->Df{
 let p=df_two_prod(a.hi,b);
 return df_two_sum(p.hi,p.lo+a.lo*b);
}
fn df3_zero()->Df3{let z=Df(0.,0.);return Df3(z,z,z);}
fn df3_add(a:Df3,b:Df3)->Df3{return Df3(df_add(a.x,b.x),df_add(a.y,b.y),df_add(a.z,b.z));}
fn df3_diff(a:vec3<f32>,b:vec3<f32>)->Df3{
 return Df3(df_two_diff(a.x,b.x),df_two_diff(a.y,b.y),df_two_diff(a.z,b.z));
}
fn df3_scale(e:Df3)->Df3{
 let hi=vec3(e.x.hi,e.y.hi,e.z.hi);
 let s=max(abs(hi.x),max(abs(hi.y),abs(hi.z)));
 let bits=bitcast<u32>(s);
 if bits==0u || (bits&0x7f800000u)==0x7f800000u {return df3_zero();}
 var h=hi;
 var l=vec3(e.x.lo,e.y.lo,e.z.lo);
 var exp=i32((bits>>23u)&0xffu);
 if exp==0 {
  h=ldexp(h,vec3(64));
  l=ldexp(l,vec3(64));
  let ls=max(abs(h.x),max(abs(h.y),abs(h.z)));
  let lbits=bitcast<u32>(ls);
  if lbits==0u || (lbits&0x7f800000u)==0x7f800000u {return df3_zero();}
  exp=i32((lbits>>23u)&0xffu);
 }
 let sh=vec3(128-exp);
 h=ldexp(h,sh);
 l=ldexp(l,sh);
 return Df3(Df(h.x,l.x),Df(h.y,l.y),Df(h.z,l.z));
}
fn df3_cross(a:Df3,b:Df3)->Df3{
 return Df3(
  df_sub(df_mul(a.y,b.z),df_mul(a.z,b.y)),
  df_sub(df_mul(a.z,b.x),df_mul(a.x,b.z)),
  df_sub(df_mul(a.x,b.y),df_mul(a.y,b.x)),
 );
}
// Six exact two-product pairs yield 12 f32 terms for Shewchuk's grow_expansion
// (fixed compile-time bound; nested inside OUTLINE_MAX_INCIDENT_FACES).
const OUTLINE_EXPANSION_TERMS:u32=12u;
fn outline_orient2d_nonzero(u0:f32,v0:f32,u1:f32,v1:f32,u2:f32,v2:f32)->bool{
 if (u0==u1 && u1==u2) || (v0==v1 && v1==v2) {return false;}
 let au=outline_scaled_edge(vec3(u0,u1,u2));
 let av=outline_scaled_edge(vec3(v0,v1,v2));
 let p0=df_two_prod(au.y,av.z);
 let p1=df_two_prod(-au.z,av.y);
 let p2=df_two_prod(au.x,av.y);
 let p3=df_two_prod(-au.y,av.x);
 let p4=df_two_prod(au.z,av.x);
 let p5=df_two_prod(-au.x,av.z);
 var terms=array<f32,12>(
  p0.lo,p0.hi,p1.lo,p1.hi,p2.lo,p2.hi,p3.lo,p3.hi,p4.lo,p4.hi,p5.lo,p5.hi,
 );
 var exp=array<f32,12>();
 var len=0u;
 for(var t=0u;t<OUTLINE_EXPANSION_TERMS;t++){
  var q=terms[t];
  if q==0. {continue;}
  for(var i=0u;i<OUTLINE_EXPANSION_TERMS;i++){
   if i>=len {break;}
   let s=df_two_sum(q,exp[i]);
   q=s.hi;
   exp[i]=s.lo;
  }
  exp[len]=q;
  len+=1u;
 }
 for(var i=0u;i<OUTLINE_EXPANSION_TERMS;i++){
  if i<len && exp[i]!=0. {return true;}
 }
 return false;
}
fn df_sqrt(a:Df)->Df{
 let x=sqrt(a.hi);
 let r=df_sub(a,df_two_prod(x,x));
 return df_two_sum(x,(r.hi+r.lo)/(2.*x));
}
fn df_recip(a:Df)->Df{
 let q=1./a.hi;
 let r=df_sub(Df(1.,0.),df_mul_f32(a,q));
 return df_two_sum(q,(r.hi+r.lo)*q);
}
fn df_ldexp(a:Df,e:i32)->Df{
 if e>126 {
  let m=Df(ldexp(a.hi,64),ldexp(a.lo,64));
  return Df(ldexp(m.hi,e-64),ldexp(m.lo,e-64));
 }
 if e<-126 {
  let m=Df(ldexp(a.hi,-64),ldexp(a.lo,-64));
  return Df(ldexp(m.hi,e+64),ldexp(m.lo,e+64));
 }
 return Df(ldexp(a.hi,e),ldexp(a.lo,e));
}
fn df_half_atan(t:Df)->Df{
 let denom=df_add(Df(1.,0.),df_sqrt(df_add(Df(1.,0.),df_mul(t,t))));
 return df_mul(t,df_recip(denom));
}
fn df_atan2(y_in:Df,x_in:Df)->Df{
 let ms=max(abs(x_in.hi),abs(y_in.hi));
 let mbits=bitcast<u32>(ms);
 if mbits==0u || (mbits&0x7f800000u)==0x7f800000u {return Df(0.,0.);}
 var x=x_in;
 var y=y_in;
 var mexp=i32((mbits>>23u)&0xffu);
 if mexp==0 {
  x=df_ldexp(x,64);
  y=df_ldexp(y,64);
  let lbits=bitcast<u32>(max(abs(x.hi),abs(y.hi)));
  if lbits==0u || (lbits&0x7f800000u)==0x7f800000u {return Df(0.,0.);}
  mexp=i32((lbits>>23u)&0xffu);
 }
 let sh=128-mexp;
 x=df_ldexp(x,sh);
 y=df_ldexp(y,sh);
 let neg_x=x.hi<0. || (x.hi==0. && x.lo<0.);
 var ax=x;
 if neg_x {ax=Df(-x.hi,-x.lo);}
 let neg_y=y.hi<0. || (y.hi==0. && y.lo<0.);
 var ay=y;
 if neg_y {ay=Df(-y.hi,-y.lo);}
 let swap=ay.hi>ax.hi || (ay.hi==ax.hi && ay.lo>ax.lo);
 var num=ay;
 var den=ax;
 if swap {
  num=ax;
  den=ay;
 }
 let t=df_mul(num,df_recip(den));
 let u=df_half_atan(df_half_atan(df_half_atan(t)));
 let u2=df_mul(u,u);
 var p=Df(0.0769230798,-2.86560797e-09);
 p=df_add(Df(-0.0909090936,2.70930212e-09),df_mul(u2,p));
 p=df_add(Df(0.111111112,-8.27842295e-10),df_mul(u2,p));
 p=df_add(Df(-0.142857149,6.386212e-09),df_mul(u2,p));
 p=df_add(Df(0.200000003,-2.98023228e-09),df_mul(u2,p));
 p=df_add(Df(-0.333333343,9.93410776e-09),df_mul(u2,p));
 p=df_add(Df(1.,0.),df_mul(u2,p));
 var ang=df_ldexp(df_mul(u,p),3);
 if swap {ang=df_sub(Df(1.57079637,-4.37113883e-08),ang);}
 if neg_x {ang=df_sub(Df(3.14159274,-8.74227766e-08),ang);}
 return ang;
}
fn outline_face_local(p0:vec3<f32>,p1:vec3<f32>,p2:vec3<f32>)->Df3{
 let pm=max(max(abs(p0),abs(p1)),abs(p2));
 let ps=max(pm.x,max(pm.y,pm.z));
 let pbits=bitcast<u32>(ps);
 if pbits==0u || (pbits&0x7f800000u)==0x7f800000u {return df3_zero();}
 // Reject exactly collinear local triangles before f32 subtraction.
 if !outline_orient2d_nonzero(p0.y,p0.z,p1.y,p1.z,p2.y,p2.z)
  && !outline_orient2d_nonzero(p0.z,p0.x,p1.z,p1.x,p2.z,p2.x)
  && !outline_orient2d_nonzero(p0.x,p0.y,p1.x,p1.y,p2.x,p2.y) {
  return df3_zero();
 }
 var q0=p0;
 var q1=p1;
 var q2=p2;
 let pexp=i32((pbits>>23u)&0xffu);
 if pexp>=253 {
  q0=ldexp(q0,vec3(-2));
  q1=ldexp(q1,vec3(-2));
  q2=ldexp(q2,vec3(-2));
 }else if pexp<=1 {
  q0=ldexp(q0,vec3(64));
  q1=ldexp(q1,vec3(64));
  q2=ldexp(q2,vec3(64));
 }
 let ula=df3_scale(df3_diff(q1,q0));
 let ulb=df3_scale(df3_diff(q2,q0));
 let wn=df3_cross(ula,ulb);
 let nh=vec3(wn.x.hi,wn.y.hi,wn.z.hi);
 let s=max(abs(nh.x),max(abs(nh.y),abs(nh.z)));
 let sbits=bitcast<u32>(s);
 if sbits==0u || (sbits&0x7f800000u)==0x7f800000u {return df3_zero();}
 // Keep full double-single precision through normalization and atan2 so
 // nearly opposite faces preserve their low-order difference before summing.
 var sh_h=nh;
 var sh_l=vec3(wn.x.lo,wn.y.lo,wn.z.lo);
 var swn_exp=i32((sbits>>23u)&0xffu);
 var lifted=false;
 if swn_exp==0 {
  sh_h=ldexp(sh_h,vec3(64));
  sh_l=ldexp(sh_l,vec3(64));
  let ls=max(abs(sh_h.x),max(abs(sh_h.y),abs(sh_h.z)));
  let lbits=bitcast<u32>(ls);
  if lbits==0u || (lbits&0x7f800000u)==0x7f800000u {return df3_zero();}
  swn_exp=i32((lbits>>23u)&0xffu);
  lifted=true;
 }
 let swn_sh=128-swn_exp;
 sh_h=ldexp(sh_h,vec3(swn_sh));
 sh_l=ldexp(sh_l,vec3(swn_sh));
 let swn=Df3(Df(sh_h.x,sh_l.x),Df(sh_h.y,sh_l.y),Df(sh_h.z,sh_l.z));
 let len2=df_add(df_add(df_mul(swn.x,swn.x),df_mul(swn.y,swn.y)),df_mul(swn.z,swn.z));
 if len2.hi<=0. {return df3_zero();}
 let len_swn=df_sqrt(len2);
 let inv=df_recip(len_swn);
 var area=df_ldexp(len_swn,-swn_sh);
 if lifted {area=df_ldexp(area,-64);}
 let d=df_add(df_add(df_mul(ula.x,ulb.x),df_mul(ula.y,ulb.y)),df_mul(ula.z,ulb.z));
 let angle=df_atan2(area,d);
 return Df3(
  df_mul(df_mul(swn.x,inv),angle),
  df_mul(df_mul(swn.y,inv),angle),
  df_mul(df_mul(swn.z,inv),angle),
 );
}
fn outline_world_offset(c:vec4<f32>,pv:mat4x4<f32>,normal:vec3<f32>)->vec2<f32>{
 if c.w<=1e-12 {return vec2(0.);}
 let scaled=outline_scaled_edge(normal);
 if dot(scaled,scaled)<=0. {return vec2(0.);}
 let d=pv*vec4(normalize(scaled),0.);
 return outline_project(c,d,view.output_size,ink.width,ink.limits);
}
fn outline_cofactor_axis(
 a0:ExpF,b0:ExpF,c0:ExpF,d0:ExpF,sx:ExpF,
 a1:ExpF,b1:ExpF,c1:ExpF,d1:ExpF,sy:ExpF,
 a2:ExpF,b2:ExpF,c2:ExpF,d2:ExpF,sz:ExpF,
)->ExpF{
 let t0=expf_mul(expf_sub(expf_mul(a0,b0),expf_mul(c0,d0)),sx);
 let t1=expf_mul(expf_sub(expf_mul(a1,b1),expf_mul(c1,d1)),sy);
 let t2=expf_mul(expf_sub(expf_mul(a2,b2),expf_mul(c2,d2)),sz);
 return expf_add3(t0,t1,t2);
}
fn outline_offset(c:vec4<f32>,pv:mat4x4<f32>,model:mat4x4<f32>,n:vec3<f32>,mirrored:bool)->vec2<f32>{
 if c.w<=1e-12 {return vec2(0.);}
 let scaled=outline_scaled_edge(n);
 if dot(scaled,scaled)<=0. {return vec2(0.);}
 let sx=expf_from(scaled.x);
 let sy=expf_from(scaled.y);
 let sz=expf_from(scaled.z);
 let m0x=expf_from(model[0].x);let m0y=expf_from(model[0].y);let m0z=expf_from(model[0].z);
 let m1x=expf_from(model[1].x);let m1y=expf_from(model[1].y);let m1z=expf_from(model[1].z);
 let m2x=expf_from(model[2].x);let m2y=expf_from(model[2].y);let m2z=expf_from(model[2].z);
 let wx=outline_cofactor_axis(m1y,m2z,m1z,m2y,sx,m2y,m0z,m2z,m0y,sy,m0y,m1z,m0z,m1y,sz);
 let wy=outline_cofactor_axis(m1z,m2x,m1x,m2z,sx,m2z,m0x,m2x,m0z,sy,m0z,m1x,m0x,m1z,sz);
 let wz=outline_cofactor_axis(m1x,m2y,m1y,m2x,sx,m2x,m0y,m2y,m0x,sy,m0x,m1y,m0y,m1x,sz);
 var e_max=-10000;
 if wx.m!=0. {e_max=max(e_max,wx.e);}
 if wy.m!=0. {e_max=max(e_max,wy.e);}
 if wz.m!=0. {e_max=max(e_max,wz.e);}
 if e_max==-10000 {return vec2(0.);}
 let world_n=vec3(
  select(0.,outline_ldexp_f32(wx.m,wx.e-e_max),wx.m!=0.),
  select(0.,outline_ldexp_f32(wy.m,wy.e-e_max),wy.m!=0.),
  select(0.,outline_ldexp_f32(wz.m,wz.e-e_max),wz.m!=0.),
 )*select(1.,-1.,mirrored);
 return outline_world_offset(c,pv,world_n);
}
// 128 covers high-valence poles well beyond typical triangle fans.
// Larger groups are prepared empty for every seam copy.
const OUTLINE_MAX_INCIDENT_FACES:u32=128u;
const OUTLINE_ZERO_DIRECTION:f32=1e-12;
@vertex fn ink_vs(@builtin(vertex_index) draw_vertex:u32,drawn:DrawInstance)->Fragment {
 var dummy:Fragment;
 dummy.clip=SCENE_DUMMY_CLIP;
 if drawn_dummy(drawn,draw_vertex){return dummy;}
 let mesh=drawn.mesh;
 let obj=drawn.object;
 let index=drawn_index(drawn,draw_vertex);
 let stream=outline_stream(mesh);
 if index>=stream.indices {return dummy;}
 let vi=scene_pulled_vertex(mesh,index);
 if vi>=stream.vertices {return dummy;}
 let word=outline_words[stream.start+vi];
 var v=scene_source_vertex(obj,mesh,index);
 var n=vec3(0.);
 var last=vec3(0.);
 let object=objects[obj];
 let mirrored=object_mirrored(obj);
 let prev_mirrored=(object.flags&OBJECT_PREVIOUS_MIRRORED)!=0u;
 if stream.deforming {
  if word<stream.vertices || word>stream.end-stream.start || stream.end-stream.start-word<2u {return dummy;}
  let group=stream.start+word;
  let first=outline_words[group];
  let count=outline_words[group+1u];
  if first>=stream.vertices || count>OUTLINE_MAX_INCIDENT_FACES || count>stream.end-group-2u {return dummy;}
  v.position=scene_deformed_position(object.deformed_positions,mesh,first);
  v.previous_position=scene_deformed_position(object.previous_positions,mesh,first);
  var sum=df3_zero();
  var last_sum=df3_zero();
  var abs_sum=vec3(0.);
  var last_abs_sum=vec3(0.);
  for(var j=0u;j<OUTLINE_MAX_INCIDENT_FACES;j++){
   if j>=count {break;}
   let corner=outline_words[group+2u+j];
   if corner>=stream.indices || corner>0xfffffffdu {return dummy;}
   let face=corner/3u*3u;
   if face+2u>=stream.indices {return dummy;}
   let a=scene_pulled_vertex(mesh,face+(corner+1u)%3u);
   let b=scene_pulled_vertex(mesh,face+(corner+2u)%3u);
   if a>=stream.vertices || b>=stream.vertices {return dummy;}
   let cur=outline_face_local(
    v.position,
    scene_deformed_position(object.deformed_positions,mesh,a),
    scene_deformed_position(object.deformed_positions,mesh,b),
   );
   let old=outline_face_local(
    v.previous_position,
    scene_deformed_position(object.previous_positions,mesh,a),
    scene_deformed_position(object.previous_positions,mesh,b),
   );
   sum=df3_add(sum,cur);
   last_sum=df3_add(last_sum,old);
   abs_sum+=abs(vec3(cur.x.hi,cur.y.hi,cur.z.hi));
   last_abs_sum+=abs(vec3(old.x.hi,old.y.hi,old.z.hi));
  }
  // Drop only double-single rounding noise (~1e-14) within the shared
  // local-space zero-direction tolerance, matching rigid pack().
  let nh=vec3(sum.x.hi,sum.y.hi,sum.z.hi);
  let lh=vec3(last_sum.x.hi,last_sum.y.hi,last_sum.z.hi);
  n=select(nh,vec3(0.),abs(nh)<abs_sum*OUTLINE_ZERO_DIRECTION);
  last=select(lh,vec3(0.),abs(lh)<last_abs_sum*OUTLINE_ZERO_DIRECTION);
 }else if word!=0x80008000u {
  n=octahedral_decode(unpack2x16snorm(word));
  last=n;
 }
 let rest=MaterialVertex(v.position,v.normal,v.tangent,v.uv,v.color,v.shader_data,vec4(0.));
 var o=vertex(obj,rest,v.uv1,v.previous_position);
 o.source_id=v.source_id;
 let c=view.stable_view_projection*object_world_point(obj,v.position);
 let p=view.previous_view_projection*(object.previous_model*vec4(v.previous_position,1.));
 let offset=outline_offset(c,view.stable_view_projection,object.model,n,mirrored);
 let prev=outline_offset(p,view.previous_view_projection,object.previous_model,last,prev_mirrored);
 o.current_clip=vec3(outline_add(c.xy,offset),c.w);
 o.previous_clip=vec3(outline_add(p.xy,prev),p.w);
 o.clip=vec4(outline_add(o.clip.xy,offset),o.clip.zw);
 return o;
}
fn ink_stable(i:Fragment)->StableOutput{
 unlit_alpha_discard(i,false);
 var safe=i;
 if dot(i.normal,i.normal)<1e-12 {safe.normal=vec3(0.,0.,-1.);}
 return stable_unlit(safe,false);
}
fn ink_color()->vec4<f32>{
 return camera_color(shade_unlit(unlit_surface(vec4(ink.color,1.),vec3(0.))));
}
@fragment fn ink_fused_fs(i:Fragment)->FusedOpaqueOutput{
 let s=ink_stable(i);
 return FusedOpaqueOutput(s.normal,s.material,s.motion,s.f0,ink_color(),vec4(0.),i.source_id,s.anisotropy);
}
@fragment fn ink_stable_fs(i:Fragment)->StableOutput{return ink_stable(i);}
@fragment fn ink_legacy_fs(i:Fragment)->LegacyStableOutput{
 let s=ink_stable(i);
 return LegacyStableOutput(s.normal,s.material,s.motion,s.f0);
}
@fragment fn ink_anisotropy_fs(i:Fragment)->@location(0) vec4<f32>{return ink_stable(i).anisotropy;}
@fragment fn ink_color_fs(i:Fragment)->SourceOutput{
 unlit_alpha_discard(i,false);
 return SourceOutput(ink_color(),vec4(0.),fragment_velocity(i),i.source_id);
}
