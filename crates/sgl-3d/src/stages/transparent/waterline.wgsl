// Adapted from WebGL Water, renderer.js (intersectCube and the two
// water shaders), 73eda8be832b649367b25ea5690c1f0181bb56ad.
// Copyright 2011 Evan Wallace
// Released under the MIT license. See LICENSE-webgl-water.txt.
// Changed: finite scene bounds, receiver/opaque depth, clipped top,
// dielectric Fresnel and SGL's fog, volume and temporal composition.
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var<uniform> frame:Frame;
@group(0) @binding(2) var<uniform> basin:Basin;
@group(0) @binding(3) var<storage,read> waves:array<vec4f>;
@group(0) @binding(4) var opaque:texture_depth_2d;
@group(0) @binding(5) var nearest:texture_depth_2d;
@group(0) @binding(6) var receivers:texture_2d<f32>;
@group(0) @binding(7) var background:texture_2d<f32>;
@group(0) @binding(8) var picture:texture_2d<f32>;
@group(0) @binding(9) var fog_volume:texture_3d<f32>;
@group(0) @binding(10) var fog_sampler:sampler;
@group(0) @binding(11) var sky:texture_2d_array<f32>;
@group(0) @binding(12) var previous_path:texture_2d<u32>;
@group(0) @binding(13) var motion:texture_2d<f32>;

// Same two triangles as a field cell in the receiver mesh. A cell
// centre is at (i+.5,j+.5), with the diagonal from +X to +Z.
fn wave_at(world:vec3f)->vec3f {
 if basin.side==0u {return vec3f(0.);}
 let uv=(world.xz-basin.low.xz)/(basin.high.xz-basin.low.xz);
 let cell=clamp(uv*f32(basin.side)-.5,vec2f(0.),vec2f(f32(basin.side-1u)));
 let first=min(vec2u(cell),vec2u(basin.side-2u));
 let f=cell-vec2f(first);
 let i=first.x+basin.side*first.y;
 let b=waves[i+1u].xyz;
 let c=waves[i+basin.side].xyz;
 if f.x+f.y<=1. {
  return waves[i].xyz*(1.-f.x-f.y)+b*f.x+c*f.y;
 }
 return waves[i+basin.side+1u].xyz*(f.x+f.y-1.)+b*(1.-f.y)+c*(1.-f.x);
}
fn above(point:vec3f)->f32 {
 return point.y-basin.high.y-wave_at(point).x;
}
// Clip against XZ and the floor. The receiver, not a flat box lid,
// supplies the top. An axis-parallel ray on a wall stays finite.
fn bounds(start:vec3f,ray:vec3f,hit:f32)->vec2f {
 let parallel=ray==vec3f(0.);
 if any(parallel & (start<basin.low)) || any(parallel.xz & (start.xz>basin.high.xz)) {
  return vec2f(0.);
 }
 let inv=1./select(ray,vec3f(1.),parallel);
 let a=(basin.low-start)*inv;
 let b=(basin.high-start)*inv;
 let lo=select(min(a,b),vec3f(0.),parallel);
 let hi=select(max(a,b),vec3f(hit),parallel);
 let floor_entry=select(0.,a.y,ray.y>0.);
 let floor_exit=select(hit,a.y,ray.y<0.);
 return vec2f(max(max(0.,floor_entry),max(lo.x,lo.z)),min(min(hit,floor_exit),min(hi.x,hi.z)));
}

struct Path {
 span:vec2f,
 surface:f32,
 normal:vec3f,
 kind:u32,
}
const WET:u32=1u;
const NEAR_WET:u32=2u;
const ENTER:u32=4u;
const EXIT:u32=8u;
const INTERNAL:u32=16u;
// Each triangle is affine. Visit its endpoints in order, including
// crossings of the cell diagonal x+z = integer. Clamped rim strips
// are affine too. At most 4N+1 spans across an N by N field, plus
// simultaneous edge ties. Cover 1024 cells per axis. If a larger
// grazing walk exhausts the budget, only keep proven wet distance.
const WAVE_SPANS:u32=4100u;
fn field_interval(start:vec3f,ray:vec3f,limits:vec2f)->vec2f {
 let height=start.y-basin.high.y;
 if basin.side==0u {
  if ray.y==0. {return select(vec2f(0.),limits,height<0.);}
  let t=clamp(-height/ray.y,limits.x,limits.y);
  return select(vec2f(t,limits.y),vec2f(limits.x,t),ray.y>0.);
 }
 // Skip everything strictly above or below the displacement band.
 let heights=height+limits*ray.y;
 if min(heights.x,heights.y)>=basin.bound {return vec2f(0.);}
 if max(heights.x,heights.y)< -basin.bound {return limits;}
 var band=limits;
 if ray.y!=0. {
  let edges=(vec2f(-basin.bound,basin.bound)-height)/ray.y;
  band=clamp(vec2f(min(edges.x,edges.y),max(edges.x,edges.y)),limits.xx,limits.yy);
 }
 let scale=f32(basin.side)/(basin.high.xz-basin.low.xz);
 let cell=(start.xz+ray.xz*band.x-basin.low.xz)*scale-.5;
 let velocity=ray.xz*scale;
 let v=vec3f(velocity,velocity.x+velocity.y);
 let u=vec3f(cell,cell.x+cell.y)*sign(v);
 let stride=1./select(abs(v),vec3f(1.),v==vec3f(0.));
 var next=select(vec3f(band.x)+(floor(u)+1.-u)*stride,vec3f(SCENE_DEPTH_FAR),v==vec3f(0.));
 var t=band.x;
 var h=above(start+t*ray);
 var entry=select(t,limits.x,heights.x< -basin.bound);
 var wet=h<0. || heights.x< -basin.bound;
 for(var i=0u;i<WAVE_SPANS;i++){
  let stop=min(band.y,min(next.x,min(next.y,next.z)));
  let end=above(start+stop*ray);
  if wet!=(end<0.) {
   let crossing=mix(t,stop,select(0.,saturate(h/(h-end)),h!=end));
   if wet {return vec2f(entry,crossing);}
   entry=crossing;
   wet=true;
  }
  if stop>=band.y {
   if wet {return vec2f(entry,limits.y);}
   // At a clamped trough the last triangle ends exactly on the
   // surface. Only the tail below the displacement band is wet.
   if heights.y< -basin.bound {return vec2f(stop,limits.y);}
   return vec2f(0.);
  }
  next+=select(vec3f(0.),stride,next<=vec3f(stop));
  t=stop;
  h=end;
 }
 return select(vec2f(0.),vec2f(entry,t),wet);
}
fn classify(start:vec3f,ray:vec3f,near:f32,hit:f32,receiver:f32,record:vec4f)->Path {
 let limits=bounds(start,ray,hit);
 let dry=Path(vec2f(0.),0.,vec3f(0.),0u);
 if limits.y<=limits.x {return dry;}
 var span=field_interval(start,ray,limits);
 var side=0u;
 var cross_at=0.;
 var normal=vec3f(0.,1.,0.);
 let entering=span.x>limits.x || (span.x==limits.x && above(start+limits.x*ray)==0. && ray.y<0.);
 if entering {side=ENTER;cross_at=span.x;}
 else if span.y<limits.y {side=EXIT;cross_at=span.y;}
 // Raster owns an exposed top, including custom vertex displacement.
 // A clipped crest or a crossing in the rim can precede that record.
 let exposed=record.a!=0. && receiver>=limits.x && receiver<=limits.y;
 let xz=start.xz+cross_at*ray.xz;
 let edge=min(xz-basin.low.xz,basin.high.xz-xz);
 let rim=any(edge*f32(basin.side)<.5*(basin.high.xz-basin.low.xz));
 let earlier=span.y>span.x && side!=0u && (cross_at<near ||
     (basin.side!=0u && cross_at<receiver && (rim || span.y<=receiver)));
 if exposed && !earlier {
  cross_at=receiver;
  side=select(ENTER,EXIT,record.a<0.);
  normal=gbuffer_receiver_lobe(record).normal;
  if side==EXIT {span=vec2f(limits.x,receiver);}
  else {span=vec2f(receiver,select(limits.y,span.y,span.y>receiver));}
 } else if side!=0u {
  let wave=wave_at(start+ray*cross_at);
  normal=normalize(vec3f(wave.y,1.,wave.z));
 }
 if span.y<=span.x {return dry;}
 if dot(ray,normal)>0. {normal=-normal;}
 let at_near=near>=span.x && near<span.y;
 return Path(span,cross_at,normal,WET|side|select(0u,NEAR_WET,at_near));
}
fn fresnel(ci:f32,ct:f32,eta:f32)->f32 {
 if eta==1. {return 0.;}
 let s=(eta*ci-ct)/(eta*ci+ct);
 let p=(eta*ct-ci)/(eta*ct+ci);
 return .5*(s*s+p*p);
}

// Intersect a bent ray with the current sample's depth plane. Only
// accept a visible hit past the boundary. A miss has zero depth.
fn obliqueness(uv:vec2f)->f32 {
 return view_oblique_depth(view.projection,fog_froxel_ndc(uv)-2.*view.jitter);
}
fn project_hit(point:vec3f,direction:vec3f,axial:f32,from_depth:f32,depth:f32)->vec3f {
 if axial<=0. {return vec3f(0.);}
 let projected=view.view_projection*vec4f(point+direction*((depth-from_depth)/axial),1.);
 if projected.w<=0. {return vec3f(0.);}
 let offset=projected.xy/projected.w*vec2f(.5,-.5)+.5;
 if any(offset<vec2f(0.)) || any(offset>=vec2f(1.)) {return vec3f(0.);}
 let pixel=vec2i(offset*view.viewport);
 let uv=(vec2f(pixel)+.5)/view.viewport;
 let d=projected_view_depth(view.projection,textureLoad(opaque,pixel,0),obliqueness(uv));
 return select(vec3f(0.),vec3f(uv,d),d>from_depth);
}
fn radiance(uv:vec2f)->vec3f {
 return finite_scene_color(textureLoad(background,vec2i(uv*view.viewport),0)).rgb;
}
struct Beauty {
 light:vec4f,
 kind:u32,
 span:vec2f,
}
fn resolve_water(pixel:vec2i)->Beauty {
 let uv=(vec2f(pixel)+.5)/view.viewport;
 let h=view.inverse_view_projection*vec4f(uv*vec2f(2.,-2.)+vec2f(-1.,1.),1.,1.);
 let front=h.xyz/h.w;
 let forward=-vec3f(view.view[0].z,view.view[1].z,view.view[2].z);
 let ray=select(forward,normalize(front-view.eye),projection_perspective(view.projection));
 let cosine=dot(forward,ray);
 let oblique=obliqueness(uv);
 let near=projected_view_depth(view.projection,1.,oblique)/cosine;
 let start=select(front-ray*near,view.eye,projection_perspective(view.projection));
 let z=textureLoad(opaque,pixel,0);
 let zs=textureLoad(nearest,pixel,0);
 let depth=projected_view_depth(view.projection,z,oblique);
 let hit=depth/cosine;
 let receiver=projected_view_depth(view.projection,zs,oblique)/cosine;
 let record=select(vec4f(0.),textureLoad(receivers,pixel,0),gbuffer_under_receiver(zs,z));
 let path=classify(start,ray,near,hit,receiver,record);
 let base=finite_scene_color(textureLoad(background,pixel,0));
 if path.kind==0u {
  return Beauty(vec4f(fog_composite(base.rgb,air_segment(uv,0.,depth,z==0.)),base.a),0u,vec2f(0.));
 }
 var id=path.kind;
 let top=(id&(ENTER|EXIT))!=0u;
 let up=(id&EXIT)!=0u;
 var reflected=vec3f(0.);
 var weight=0.;
 var sample_uv=uv;
 var sample_depth=depth;
 var background_light=base.rgb;
 var distance=path.span.y-path.span.x;
 var end_depth=path.span.y*cosine;
 if top {
  let point=start+ray*path.surface;
  let surface_depth=path.surface*cosine;
  let eta=select(1./basin.ior,basin.ior,up);
  let outgoing=refract(ray,path.normal,eta);
  let bounce=reflect(ray,path.normal);
  let internal=dot(outgoing,outgoing)==0.;
  if internal {
   weight=1.;
   id|=INTERNAL;
  } else {
   weight=fresnel(saturate(-dot(ray,path.normal)),saturate(-dot(outgoing,path.normal)),eta);
   let axial=dot(forward,outgoing);
   if (basin.flags&1u)!=0u && eta!=1. {
    let sample=project_hit(point,outgoing,axial,surface_depth,depth);
    if sample.z>0. {
     sample_uv=sample.xy;
     sample_depth=sample.z;
     background_light=radiance(sample_uv);
     if !up {
      let bent=bounds(point,outgoing,(sample_depth-surface_depth)/axial);
      distance=max(0.,field_interval(point,outgoing,bent).y);
      end_depth=surface_depth+distance*axial;
     }
    }
   }
  }
  var traced=vec4f(0.);
  if !up && record.a!=0. && path.surface==receiver && all(textureDimensions(picture)==vec2u(view.viewport)) {
   traced=finite_scene_color(textureLoad(picture,pixel,0));
  }
  if up {
   // A missing underwater reflection terminates at the basin wall.
   // Never leak the above-water environment through Snell's window.
   var reach=max(0.,bounds(point,bounce,SCENE_DEPTH_FAR).y);
   if basin.side!=0u && reach>0. {
    reach=field_interval(point,bounce,vec2f(0.,reach)).y;
   }
   let axial=dot(forward,bounce);
   let sample=project_hit(point,bounce,axial,surface_depth,depth);
   var fallback=vec3f(0.);
   if sample.z>0. && sample.z<SCENE_DEPTH_FAR {
    let travel=(sample.z-surface_depth)/axial;
    // Validate the actual texel centre and depth. Reprojecting the
    // bounce at that depth must still land in the sampled pixel.
    let coord=vec2i(sample.xy*view.viewport);
    let world=view.inverse_view_projection*vec4f(fog_froxel_ndc(sample.xy),textureLoad(opaque,coord,0),1.);
    let actual=world.xyz/world.w;
    let projected=view.view_projection*vec4f(point+travel*bounce,1.);
    let error=abs((projected.xy/projected.w-fog_froxel_ndc(sample.xy))*view.viewport);
    if travel>0. && travel<=reach && all(error<=vec2f(1.))
       && all(actual>=basin.low) && all(actual.xz<=basin.high.xz)
       && above(actual)<0. && dot(actual-point,bounce)>0. {
     reach=travel;
     fallback=radiance(sample.xy);
    }
   }
   // SSR and planar pictures store colour and confidence only.
   // Without a hit position they cannot certify a submerged bounce.
   reflected=through_water(fallback,vec3f(1.),reach);
  } else {
   let direction=pmrem_direction(bounce,frame.reflection_yaw);
   let environment=pmrem_sample(sky,fog_sampler,direction,record.z)*frame.reflection_intensity;
   reflected=traced.rgb+(1.-traced.a)*environment;
  }
 }
 let sky_hit=sample_depth==SCENE_DEPTH_FAR;
 var color=fog_composite(background_light,air_segment(sample_uv,end_depth,sample_depth,sky_hit));
 if up {color=mix(color,reflected,weight);}
 color=through_water(color,vec3f(1.),distance);
 if !up {color=mix(color,reflected,weight);}
 let fog=air_segment(uv,0.,path.span.x*cosine,sky_hit);
 // A negative exit blocks later draws beyond a totally reflecting top.
 let span=vec2f(path.span.x,select(path.span.y,-path.span.y,(id&INTERNAL)!=0u));
 return Beauty(vec4f(fog_composite(color,fog),base.a),id,span*cosine);
}
struct Water {
 @location(0) light:vec4f,
 @location(1) span:vec2f,
}
@fragment fn water_fs(@builtin(position) p:vec4f)->Water {
 let result=resolve_water(vec2i(p.xy));
 return Water(result.light,result.span);
}
struct TemporalWater {
 @location(0) light:vec4f,
 @location(1) span:vec2f,
 @location(2) reactive:vec4f,
 @location(3) composition:f32,
 @location(4) path:u32,
}
@fragment fn water_temporal_fs(@builtin(position) p:vec4f)->TemporalWater {
 let pixel=vec2i(p.xy);
 let result=resolve_water(pixel);
 let old=p.xy-textureLoad(motion,pixel,0).xy*view.viewport;
 var previous=0u;
 if (basin.flags&2u)!=0u && all(old>=vec2f(0.)) && all(old<view.viewport) {
  previous=textureLoad(previous_path,vec2i(old),0).r;
 }
 let change=select(0.,1.,previous!=result.kind);
 return TemporalWater(result.light,result.span,temporal_reactive(change),change,result.kind);
}
