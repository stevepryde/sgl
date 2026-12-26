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
@group(0) @binding(16) var<uniform> style:WaterStyle;

fn above(point:vec3f)->f32 {
 return point.y-basin.high.y-wave_at(point).height;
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
// Water capillary length sqrt(surface tension / (density * gravity))
// in metres. The near plane represents the front of the lens.
const CAPILLARY_LENGTH=0.0027;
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
// The straight and secondary rays share one invocation budget. Each
// vertex fetch has a fixed, unrolled maximum of four ocean bands.
const WAVE_SPANS:u32=4100u;
struct FieldSpan {
 span:vec2f,
 crossed_exit:bool,
}
fn field_interval(start:vec3f,ray:vec3f,limits:vec2f,from_surface:bool,remaining:ptr<function,u32>)->FieldSpan {
 let dry=FieldSpan(vec2f(0.),false);
 let height=start.y-basin.high.y;
 if basin.spacing==0. {
  if from_surface {return FieldSpan(select(vec2f(0.),limits,ray.y<0.),false);}
  if ray.y==0. {return FieldSpan(select(vec2f(0.),limits,height<0.),false);}
  let t=clamp(-height/ray.y,limits.x,limits.y);
  return FieldSpan(select(vec2f(t,limits.y),vec2f(limits.x,t),ray.y>0.),ray.y>0. && t<limits.y);
 }
 // Skip everything strictly above or below the displacement band.
 let heights=height+limits*ray.y;
 if min(heights.x,heights.y)>=basin.bound {return dry;}
 if max(heights.x,heights.y)<= -basin.bound && min(heights.x,heights.y)< -basin.bound {
  return FieldSpan(limits,false);
 }
 var band=limits;
 if ray.y!=0. {
  let edges=(vec2f(-basin.bound,basin.bound)-height)/ray.y;
  band=clamp(vec2f(min(edges.x,edges.y),max(edges.x,edges.y)),limits.xx,limits.yy);
 }
 let cell=grid_cell(start.xz+ray.xz*band.x);
 let velocity=ray.xz/basin.spacing;
 let v=vec3f(velocity,velocity.x+velocity.y);
 let u=vec3f(cell,cell.x+cell.y)*sign(v);
 let stride=1./select(abs(v),vec3f(1.),v==vec3f(0.));
 var next=select(vec3f(band.x)+(floor(u)+1.-u)*stride,vec3f(SCENE_DEPTH_FAR),v==vec3f(0.));
 var t=band.x;
 // A secondary ray starts exactly at the measured interface. Ignore
 // depth quantization there and stop even at an immediate exit.
 var h=select(above(start+t*ray),0.,from_surface);
 var entry=select(t,limits.x,heights.x< -basin.bound);
 var wet=from_surface || h<0. || heights.x< -basin.bound;
 for(var i=0u;i<WAVE_SPANS;i++){
  if *remaining==0u {break;}
  *remaining-=1u;
  let stop=min(band.y,min(next.x,min(next.y,next.z)));
  let end=above(start+stop*ray);
  let end_wet=end<0. || (stop>=band.y && heights.y< -basin.bound && end<=0.);
  if wet!=end_wet {
   let crossing=mix(t,stop,select(0.,saturate(h/(h-end)),h!=end));
   if wet {return FieldSpan(vec2f(entry,crossing),crossing<limits.y);}
   entry=crossing;
   wet=true;
  }
  if stop>=band.y {
   if wet {return FieldSpan(vec2f(entry,limits.y),false);}
   // At a clamped trough the last triangle ends exactly on the
   // surface. Only the tail below the displacement band is wet.
   if heights.y< -basin.bound {return FieldSpan(vec2f(stop,limits.y),false);}
   return dry;
  }
  next+=select(vec3f(0.),stride,next<=vec3f(stop));
  t=stop;
  h=end;
 }
 return FieldSpan(select(vec2f(0.),vec2f(entry,t),wet),false);
}
fn wet_reach(point:vec3f,direction:vec3f,reach:f32,remaining:ptr<function,u32>)->f32 {
 if reach<=0. {return 0.;}
 let wet=field_interval(point,direction,vec2f(0.,reach),true,remaining);
 return wet.span.y-wet.span.x;
}
fn classify(start:vec3f,ray:vec3f,near:f32,hit:f32,receiver:f32,record:vec4f,remaining:ptr<function,u32>)->Path {
 let limits=bounds(start,ray,hit);
 let dry=Path(vec2f(0.),0.,vec3f(0.),0u);
 if limits.y<=limits.x {return dry;}
 let field=field_interval(start,ray,limits,false,remaining);
 var span=field.span;
 var side=0u;
 var cross_at=0.;
 var normal=vec3f(0.,1.,0.);
 let entering=span.x>limits.x || (span.x==limits.x && above(start+limits.x*ray)==0. && ray.y<0.);
 if entering {side=ENTER;cross_at=span.x;}
 else if field.crossed_exit {side=EXIT;cross_at=span.y;}
 // Raster owns an exposed top, including custom vertex displacement.
 // A clipped crest or a crossing in the rim can precede that record.
 let exposed=record.a!=0. && receiver>=limits.x && receiver<=limits.y;
 let xz=start.xz+cross_at*ray.xz;
 let edge=min(xz-basin.low.xz,basin.high.xz-xz);
 let rim=any(edge<vec2f(.5*basin.spacing));
 let earlier=span.y>span.x && side!=0u && (cross_at<near ||
     (basin.spacing>0. && cross_at<receiver && (rim || span.y<=receiver)));
 if exposed && !earlier {
  cross_at=receiver;
  side=select(ENTER,EXIT,record.a<0.);
  normal=gbuffer_receiver_lobe(record).normal;
  if side==EXIT {span=vec2f(limits.x,receiver);}
  else {span=vec2f(receiver,select(limits.y,span.y,span.y>receiver));}
 } else if side!=0u {
  normal=wave_at(start+ray*cross_at).normal;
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
 var remaining=WAVE_SPANS;
 let path=classify(start,ray,near,hit,receiver,record,&remaining);
 let base=finite_scene_color(textureLoad(background,pixel,0));
 if path.kind==0u {
  return Beauty(vec4f(fog_composite(base.rgb,air_segment(uv,0.,depth,z==0.)),base.a),0u,vec2f(0.));
 }
 var id=path.kind;
 let top=(id&(ENTER|EXIT))!=0u;
 let up=(id&EXIT)!=0u;
 let stylized=(basin.flags&BASIN_STYLIZED)!=0u;
 var reflected=vec3f(0.);
 var weight=0.;
 var sample_uv=uv;
 var sample_depth=depth;
 var background_light=base.rgb;
 // In a shallow basin the entire wet segment can precede the near plane.
 let submerged_miss=!top && (path.span.x==0. || (id&NEAR_WET)!=0u) && z==0. && basin.ior>1. && ray.y<0.;
 var distance=path.span.y-path.span.x;
 var bent_confidence=select(1.,0.,submerged_miss);
 var miss_distance=distance;
 var film=0.;
 var foam=0.;
 var end_depth=path.span.y*cosine;
 var surface_point=vec3f(0.);
 var surface_pixel=0.;
 if top {
  let point=start+ray*path.surface;
  surface_point=point;
  let surface_depth=path.surface*cosine;
  if !up && (basin.flags&12u)!=0u {
   foam=wave_at(point).foam;
  }
  var surface_normal=path.normal;
  if stylized && !up {
   let pixel_world=2.*select(1.,surface_depth,projection_perspective(view.projection))/(view.viewport.y*abs(view.projection[1].y));
   surface_pixel=pixel_world/max(0.08,abs(dot(ray,path.normal)));
   if style.cell_plates>0. {
    surface_normal=water_style_plate_normal(style,point.xz-basin.low.xz,path.normal,frame.elapsed_seconds*style.flow_speed,surface_pixel);
    if dot(ray,surface_normal)>0. {surface_normal=-surface_normal;}
   }
  }
  let eta=select(1./basin.ior,basin.ior,up);
  let outgoing=refract(ray,surface_normal,eta);
  let bounce=reflect(ray,surface_normal);
  let internal=dot(outgoing,outgoing)==0.;
  if internal {
   weight=1.;
   id|=INTERNAL;
  } else {
   weight=fresnel(saturate(-dot(ray,surface_normal)),saturate(-dot(outgoing,surface_normal)),eta);
   let axial=dot(forward,outgoing);
   let project=(basin.flags&1u)!=0u && eta!=1.;
   var reaches_wall=false;
   if !up && eta!=1. && (z==0. || project) {
    // One connected segment bounds both a projected hit and its fallback.
    bent_confidence=0.;
    let wall=bounds(point,outgoing,SCENE_DEPTH_FAR).y;
    miss_distance=wet_reach(point,outgoing,wall,&remaining);
    reaches_wall=miss_distance==wall;
   }
   if project && (up || z!=0.) {
    let sample=project_hit(point,outgoing,axial,surface_depth,depth);
    if !up && sample.z>surface_depth && sample.z<SCENE_DEPTH_FAR {
     // Confidence vanishes as the projected footprint leaves the screen,
     // intersects foreground geometry or crosses a depth discontinuity.
     let target_clip=view.view_projection*vec4f(point+outgoing*((depth-surface_depth)/axial),1.);
     let target_uv=target_clip.xy/target_clip.w*vec2f(.5,-.5)+.5;
     let margin=min(target_uv,1.-target_uv)*view.viewport;
     let footprint=2.*select(1.,sample.z,projection_perspective(view.projection))/(view.viewport.y*abs(view.projection[1].y));
     let travel=(sample.z-surface_depth)/axial;
     let projected=view.view_projection*vec4f(point+travel*outgoing,1.);
     let error=length((projected.xy/projected.w-fog_froxel_ndc(sample.xy))*.5*view.viewport);
     // A floor or wall may itself be the opaque target. At an exit
     // through the top, fade fully before the footprint reaches air.
     let margin_depth=miss_distance-travel+select(0.,footprint,reaches_wall);
     bent_confidence=smoothstep(0.,1.,min(margin.x,margin.y))
      *smoothstep(0.,footprint,margin_depth)
      *smoothstep(0.,footprint,sample.z-surface_depth)
      *(1.-smoothstep(1.,2.,error));
    }
    if sample.z>0. && (up || bent_confidence>0.) {
     sample_uv=sample.xy;
     sample_depth=sample.z;
     background_light=radiance(sample_uv);
     if !up {
      distance=min(miss_distance,(sample_depth-surface_depth)/axial);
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
   // A missing underwater reflection stops at the first exit or wall.
   // Never leak the above-water environment through Snell's window.
   let wall=bounds(point,bounce,SCENE_DEPTH_FAR).y;
   var reach=wet_reach(point,bounce,wall,&remaining);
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
   // Resolve the meniscus in normal distance around the lens. At
   // grazing angles the same film spans more of the near-plane rays.
   if eta!=1. && path.span.x==path.surface {
    let incidence=saturate(-dot(ray,path.normal));
    let clearance=(path.surface-near)*incidence;
    film=1.-smoothstep(0.,CAPILLARY_LENGTH,clearance);
   }
  }
 }
 let sky_hit=sample_depth==SCENE_DEPTH_FAR;
 var color=fog_composite(background_light,air_segment(sample_uv,end_depth,sample_depth,sky_hit));
 if up {color=mix(color,reflected,weight);}
 if stylized && top && !up && style.depth_bands>0. {
  distance=(floor(distance/style.depth_bands)+0.5)*style.depth_bands;
  miss_distance=(floor(miss_distance/style.depth_bands)+0.5)*style.depth_bands;
 }
 color=through_water(color,vec3f(1.),distance);
 if !up {
  if bent_confidence<1. {
   color=mix(through_water(vec3f(0.),vec3f(1.),miss_distance),color,bent_confidence);
  }
  if stylized && top {
   let local_xz=surface_point.xz-basin.low.xz;
   let wave_height=surface_point.y-basin.high.y;
   let slope=-path.normal.xz/max(path.normal.y,0.05);
   let clock=frame.elapsed_seconds*style.flow_speed;
   let base_ref=select(ray,refract(ray,vec3f(0.,1.,0.),1./basin.ior),basin.ior>1.);
   let sun_len=dot(frame.primary_sun.sun_dir,frame.primary_sun.sun_dir);
   let sun_dir=select(normalize(vec3f(0.3,1.,0.5)),frame.primary_sun.sun_dir,sun_len>0.);
   let env_diffuse=pmrem_sample(sky,fog_sampler,vec3f(0.,1.,0.),1.)*frame.reflection_intensity;
   let styled=water_style_apply(style,local_xz,wave_height,slope,ray,base_ref,sun_dir,clock,surface_pixel,foam,color,reflected,weight,env_diffuse);
   color=styled.color;
   if style.cover_sheen>0. && styled.covered>0. {
    let cover_bounce=reflect(ray,styled.cover_up);
    let grazing=1.-saturate(-dot(ray,styled.cover_up));
    let sheen_dir=pmrem_direction(cover_bounce,frame.reflection_yaw);
    let sheen_env=pmrem_sample(sky,fog_sampler,sheen_dir,0.15)*frame.reflection_intensity;
    color+=styled.covered*style.cover_sheen*sheen_env*(0.06+0.94*grazing*grazing*grazing)*smoothstep(-0.05,0.2,cover_bounce.y);
   }
  } else {
   color=mix(color,reflected,weight);
   if foam>0. {
    // A diffuse white breaker takes the broad sky lobe instead of
    // transmitting the bottom or mirroring the sun.
    let diffuse=pmrem_sample(sky,fog_sampler,vec3f(0.,1.,0.),1.)*frame.reflection_intensity;
    color=mix(color,diffuse,foam);
   }
  }
  if film>0. {
   // At contact the transmitted ray continues through the wet lens.
   // Match the submerged view, including geometry before the bent hit.
   let straight=fog_composite(base.rgb,air_segment(uv,path.span.y*cosine,depth,z==0.));
   let wet=through_water(select(straight,vec3f(0.),z==0.),vec3f(1.),path.span.y-path.span.x+CAPILLARY_LENGTH);
   color=mix(color,wet,film);
  }
 }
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
 let style_changed=(basin.flags&BASIN_STYLE_CHANGED)!=0u && (result.kind&ENTER)!=0u;
 let change=select(0.,1.,previous!=result.kind || style_changed);
 return TemporalWater(result.light,result.span,temporal_reactive(change),change,result.kind);
}
