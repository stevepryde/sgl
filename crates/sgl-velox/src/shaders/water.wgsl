// SPDX-License-Identifier: MIT OR Apache-2.0
const extinction=vec3f(.226,.071,.092);
const scatter=vec3f(.008,.109,.135);
const OPEN_SWELL=2.42;
fn medium(c:vec3f,d:f32)->vec3f{
 let tr=exp(-extinction*max(d,0.));
 return c*tr+scatter*(1.-tr)*vec3f(.74,.87,1.26);
}
// Ten pairs of swell and chop frequencies cover the geometric wave band.
const WAVE_BANDS=10;
fn wave(x:vec2f)->vec3f{
 let t=cam.eye.w;
 let swell=swell_at(x);

 var result=vec3f(0.);
 for(var i=0;i<WAVE_BANDS;i++){
  let j=f32(i);
  let a=2.4*j-.96;
  let dir=vec2f(cos(a),sin(a));
  let k=.32*exp2(.39*j);
  let q=k*dot(dir,x)+t*sqrt(k*9.81);
  let amp=OPEN_SWELL*.19*exp2(-.51*j)*swell;
  result+=vec3f(sin(q),-dir*k*cos(q))*amp;
  let small=1.55*exp2(.37*j);
  let phase=small*dot(dir,x)+t*sqrt(9.81*small);
  result+=vec3f(sin(phase),-dir*small*cos(phase))*(.08*.199*exp2(-.46*j));
 }
 return result+local_wave(x,t);
}
struct Ocean{@builtin(position) clip:vec4f,@location(0) @interpolate(perspective,centroid) p:vec3f,@location(1) @interpolate(perspective,centroid) slope:vec2f}
@vertex fn ocean(@builtin(vertex_index) id:u32)->Ocean{
 let k=vec2f(f32(id%GRID_WIDTH),f32(id/GRID_WIDTH))-164.;
 let outer=k-clamp(k,vec2f(0.),vec2f(511.));
 let extra=.33*max(abs(outer)-120.,vec2f(0.));
 let x=water_origin+(k+.5+2.*outer)*.1875+sign(outer)*extra*extra*extra;
 let w=wave(x);
 let p=vec3f(x.x,w.x,x.y);
 return Ocean(project(p),p,w.yz);
}
@fragment fn water(v:Ocean)->@location(0) vec4f{
 let uv=v.clip.xy*cam.viewport.zw;
 let x=v.p.xz;let t=cam.eye.w;
 let ray=normalize(v.p-cam.eye.xyz);let dist=distance(v.p,cam.eye.xyz);
 let swell=swell_at(x);
 let pixel=max(length(dpdx(x)),length(dpdy(x)));
 let fine=ripples(x,t,pixel);
 let slope=v.slope+fine.xy*.81;
 let n=normalize(vec3f(slope.x,1.,slope.y));
 let facing=saturate(-dot(ray,n));
 let depth=clamp(dot(v.p-cam.eye.xyz,cam.fwd.xyz),cam.fwd.w,3000.);
 let uv0=textureSampleLevel(scene,linear,uv,0.);
 let thickness=max(0.,uv0.a-depth);
 let refraction=(refract(ray,n,1./1.333)-ray);
 let delta=vec2f(dot(cam.right.xyz,refraction),-dot(cam.up.xyz,refraction));
 let edge=min(uv,1.-uv);
 let offset_uv=delta*min(.20,thickness*.37/max(dist,1.));
 let bend=uv+offset_uv*smoothstep(vec2f(0.),vec2f(.31),edge);
 let bent=textureSampleLevel(scene,linear,bend,0.);
 let bottom=select(uv0,bent,bent.a>depth);
 let d=max(0.,bottom.a-depth)*length(direction(uv));
 var jade=medium(bottom.rgb,d);
 jade=mix(jade,vec3f(.005,.045,.068),smoothstep(15.,50.,d)*.84);
 let lit=visibility(v.p,vec3f(0,1,0),dist);
 let caustic=caustic_lines(v.p+refract(ray,n,1./1.333)*min(5.,d),t);
 jade+=vec3f(.006,.074,.056)*lit*(.6+2.3*caustic)*(1.-exp(-d*.36));
 let r=reflect(ray,n);
 let distortion=vec2f(dot(r,cam.right.xyz),-dot(r,cam.up.xyz));
 let flat=reflect(ray,vec3f(0,1,0));
 let offset=distortion-vec2f(dot(flat,cam.right.xyz),-dot(flat,cam.up.xyz));
 let shift=offset*vec2f(.31,.45)+vec2f(0.,v.p.y/max(2.,dist));
 let mirror_uv=uv+shift*smoothstep(vec2f(0.),vec2f(.28),edge);
 let mirror=textureSampleLevel(planar,linear,clamp(mirror_uv,vec2f(0.),vec2f(1.)),0.).rgb;
 let fres=.058+.93*pow(1.-facing,5.);
 let crest=smoothstep(.045,.51,v.p.y);
 let sunlit=pow(max(0.,dot(r,sun)),mix(950.,175.,swell));
 var rgb=mix(jade,mirror,mix(fres,.45+.54*fres,swell))+lit*solar*sunlit*.47;
 rgb+=vec3f(.016,.31,.23)*crest*(.19+1.7*pow(max(0.,dot(ray,sun)),4.))*(1.-fres);
 let shore=coast_distance(x);
 let churn=churn_at(x);
 let drift=x+vec2f(-.34,.47)*t;
 let froth=clouds(drift*1.43+v.p.y);
 let lace=noise(drift*7.4+froth*3.6);
 let foam=max((1.-smoothstep(.12,1.12,shore))*.31,1.-smoothstep(1.8,5.3,churn+froth*1.5));
 let wash=max(whitewash(x,t,swell,dist),max(foam,crest*smoothstep(.28,.52,length(slope)))*smoothstep(.28,.86,froth+.35*lace));
 rgb=mix(rgb,vec3f(.74,.94,.98)*(.51+lit*.84+.41*lace),wash*.94);
 if dot(ray,n)>0. && cam.eye.y<.08 {
  let window=smoothstep(.58,.83,dot(ray,n));
  let underside=mix(vec3f(.014,.16,.20)+vec3f(.057,.25,.28)*(froth+.48*caustic),bent.rgb,window);
  rgb=mix(rgb,underside,smoothstep(.0,.13,dot(ray,n))*smoothstep(-.075,.045,-cam.eye.y));
 }
 let horizon=smoothstep(150.,400.,dist)*(1.-smoothstep(0.,.064,abs(ray.y)));
 return vec4f(mix(fog(rgb,dist,ray),vec3f(.68,.76,.79),.76*horizon),depth);
}

struct Particle{@builtin(position) clip:vec4f,@location(0) uv:vec2f,@location(1) color:vec4f,@location(2) @interpolate(flat) kind:u32}
@vertex fn billboard(@builtin(vertex_index) i:u32,@builtin(instance_index) j:u32)->Particle{
 let s=sprites[j];let k=s[1];
 let uv=array(vec2f(-1,-1),vec2f(-1,1),vec2f(1,1),vec2f(1,1),vec2f(1,-1),vec2f(-1,-1))[i];
 let a=cos(k.z);let b=sin(k.z);
 let delta=mat2x2f(a,b,-b,a)*(k.xy*.5*uv);
 let p=s[0].xyz+cam.right.xyz*delta.x-cam.up.xyz*delta.y;
 return Particle(project(p),uv,s[2],u32(s[0].w));
}
@fragment fn particle(v:Particle)->@location(0) vec4f{
 return sprite_color(v);
}
