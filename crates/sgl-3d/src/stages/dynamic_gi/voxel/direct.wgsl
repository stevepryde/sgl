// Structural visibility. Bias the walk one cell along the emitting face's
// geometric normal (and maintain one-cell clearance on coarser handovers) so
// grazing rays never self-shadow on adjacent voxels of the same surface.
// Local segments stop before testing the light's own destination cell so
// ceiling- or wall-mounted lights never self-occlude on their backing surface.
@group(1) @binding(1) var<storage,read> surfaces:array<VoxelSurface>;
@group(1) @binding(2) var<storage,read_write> direct_torus:array<vec2<u32>>;
@group(1) @binding(3) var structural:texture_3d<f32>;
@group(1) @binding(5) var<storage,read> descriptors:ActiveFaces;

fn direct_face_position(i:u32)->vec3<u32>{
 let group=2u*(i/GI_FACE_GROUP);
 let lane=i%GI_FACE_GROUP;
 let span=descriptors.faces[group+1u];
 if lane>=span>>24u { return vec3(0xffffffffu); }
 let word=descriptors.faces[group]+active_faces.faces[(span&0xffffffu)+lane];
 return vec3(word&1023u,(word>>10u)&255u,word>>18u);
}
fn store_direct(g:VoxelGiUniform,c:u32,cell:vec3<u32>,f:u32,rgb:vec3<f32>,alpha:f32){
 let out=min(vec3(65504.),rgb);
 let idx=voxel_index(g,c,cell)*VOXEL_FACES+f;
 direct_torus[idx]=vec2(pack2x16float(out.rg),pack2x16float(vec2(out.b,alpha)));
}

// At most three crossings per cell of the largest side, plus handovers.
const VISITS=VOXEL_CASCADES*(3u*48u+1u);
const SKY_RAYS=4u;
// Reserve full-length walks for sky and every sun, plus sixteen
// diagonal local segments. Shorter segments share the remaining steps.
const DIRECT_VISIBILITY_BUDGET:u32=VISITS*(SKY_RAYS+FRAME_DIRECTIONAL_LIGHTS+16u);
fn structural_visibility(cascade:u32,receiver:vec3<f32>,geometry:vec3<f32>,d:vec3<f32>,limit:f32,sun:bool,budget:ptr<function,u32>)->f32 {
 let g=frame.dynamic_gi;
 let n=i32(g.n);
 let use_macro=g.count>3u;
 var c=cascade;
 let step=vec3<i32>(sign(d));
 let inv=1./max(abs(d),vec3(1e-20));
 let origin=receiver+geometry*g.cascades[cascade].cell;
 var pos=origin;
 var origin_dist=0.;
 var distance=0.;
 var visible=1.;
 var q=vec3(0);
 var at=vec3(0.);
 var stride=vec3(0.);
 var checked_block=vec3(-1);
 var enter=true;
 for(var i=0u;i<VISITS;i++){
  if *budget==0u { return 0.; }
  *budget-=1u;
  let grid=g.cascades[c];
  if enter {
   let lift=max(0.,grid.cell-dot(pos-receiver,geometry));
   pos+=geometry*lift;
   at=(pos-grid.origin)/grid.cell;
   q=vec3<i32>(select(floor(at),ceil(at)-1.,d<vec3(0.)));
   stride=select(vec3(1e30),inv*grid.cell,step!=vec3(0));
   origin_dist=distance;
   checked_block=vec3(-1);
   enter=false;
  }
  if any(q<vec3(0)) || any(q>=vec3(n)) {
   c++;
   if c>=g.count { return visible; }
   pos=origin+d*distance;
   enter=true;
   continue;
  }
  let edge=q+max(step,vec3(0));
  let next=select(vec3(1e30),vec3(origin_dist)+abs(vec3<f32>(edge)-at)*stride,step!=vec3(0));
  let step_end=min(next.x,min(next.y,next.z));
  if step_end>=limit { return visible; }
  if use_macro {
   let block=(q+vec3(0,n*i32(c),0))>>vec3(2u);
   if any(checked_block!=block) {
    checked_block=block;
    let bits=u32(textureLoad(structural,block>>vec3(2u),i32(VOXEL_LAST_MIP+1u)).a);
    let low=vec3<u32>(block>>vec3(1u))&vec3(1u);
    let bit=low.x+2u*low.y+4u*low.z;
    if (bits&(1u<<bit))==0u {
     let b=vec3(origin_dist)+abs(vec3<f32>(edge+step)-at)*stride;
     let h=vec3(origin_dist)+abs(vec3<f32>(edge+2*step)-at)*stride;
     let last=vec3(origin_dist)+abs(vec3<f32>(edge+3*step)-at)*stride;
     let lane=q&vec3(3);
     let left=select(lane,vec3(3)-lane,step>vec3(0));
     let exit=select(select(next,b,left>vec3(0)),select(h,last,left>vec3(2)),left>vec3(1));
     let travel=select(vec3(1e30),exit,step!=vec3(0));
     distance=min(travel.x,min(travel.y,travel.z));
     if distance>=limit { return visible; }
     let t=vec3(distance);
     let count=vec3<i32>(next<=t)+vec3<i32>(b<=t)+vec3<i32>(h<=t)+vec3<i32>(last<=t);
     q+=step*count;
     continue;
    }
   }
  }
  let surface=surfaces[voxel_index(g,c,vec3<u32>(q))];
  var opacity=0.;
  const AXES=3u;
  for(var j=0u;j<AXES;j++){
   if step[j]==0 || next[j]>=limit { continue; }
   let face=2u*j;
   var alpha=max(surface.albedo_opacity[face],surface.albedo_opacity[face+1u])>>24u;
   if sun { alpha=(surface.caster[face/4u]>>((face%4u)*8u))&255u; }
   opacity=max(opacity,f32(alpha)/255.);
  }
  visible*=1.-opacity;
  if visible<=0. { return 0.; }
  distance=step_end;
  let cross_axis=next<=vec3(distance);
  q+=select(vec3(0),step,cross_axis);
 }
 return 0.;
}
fn sky_escape(c:u32,p:vec3<f32>,m:VoxelMaterial,budget:ptr<function,u32>)->f32 {
 let g=frame.dynamic_gi;
 if g.count>3u {
  let cost=g.cones*g.steps;
  *budget-=min(*budget,cost);
  return 1.-saturate(voxel_diffuse(structural,linear_sampler,g,p,m.normal,m.geometry).a);
 }
 let basis=voxel_basis(m.normal);
 var sum=0.;
 for(var i=0u;i<SKY_RAYS;i++){
  sum+=structural_visibility(c,p,m.geometry,normalize(basis*VOXEL_FOUR[i]),1e30,false,budget);
 }
 return .25*sum;
}
@compute @workgroup_size(GI_FACE_GROUP)
fn direct(@builtin(global_invocation_id) lane:vec3<u32>){
 let id=direct_face_position(lane.x);
 if id.x==0xffffffffu { return; }
 let g=frame.dynamic_gi;
 let f=id.x/g.n;
 let c=id.y/g.n;
 let cell=id%vec3(g.n);
 let grid=g.cascades[c];
 let s=surfaces[voxel_index(g,c,cell)];
 let a=unpack4x8unorm(s.albedo_opacity[f]);
 let emission=voxel_hdr(s.emission[f]);
 let p=grid.origin+(vec3<f32>(cell)+.5)*grid.cell;
 let lit=(s.caster[1u]&(1u<<(16u+f)))!=0u;
 let material=voxel_material(p,f,grid.cell,a.rgb,lit);
 if !any(material.rho>vec3(0.)) {
  store_direct(g,c,cell,f,emission*a.a,a.a);
  return;
 }
 let list=material.list;
 let normal=material.normal;
 let field=grid_sample(p,material.geometry);
 let sky_gate=1.-field.a;
 let sun_gate=grid_sun(field);
 var budget=DIRECT_VISIBILITY_BUDGET;
 var light=gi_ambient(normal,1.)*sky_gate;
 if any(light>vec3(0.)) { light*=sky_escape(c,p,material,&budget); }
 const INV_PI=1./3.14159265359;
 if sun_gate>0. {
  for(var i=0u;i<FRAME_DIRECTIONAL_LIGHTS;i++){
   let l=frame.directional_lights[i];
   if l.illuminance<=0. { continue; }
   let d=normalize(l.direction_to_light);
   let cosine=dot(d,normal);
   if cosine<=0. || dot(d,material.geometry)<=0. {continue;}
   var v=sun_gate;
   if (l.flags&DIRECTIONAL_LIGHT_SHADOW)!=0u && l.shadow_opacity>SHADOW_OPACITY_CUTOFF {
    v*=shadow_opacity_visibility(structural_visibility(c,p,material.geometry,d,1e30,true,&budget),l.shadow_opacity);
   }
   light+=l.color*(l.illuminance*INV_PI*cosine*v);
  }
 }
 for(var i=0u;i<CLUSTER_MOST_ITEMS;i++){
  if i>=list.lights {break;}
  let l=lights[cluster_item(list.first+i)];
  if (l.flags&LIGHT_EMITS_INTO_GI)==0u { continue; }
  let reach=light_reach(l,p,normal,normal,false,0.);
  if reach.attenuation<=0. {continue;}
  let delta=l.position-p;
  var factor=max(0.,dot(normal,reach.direction))*INV_PI;
  if reach.rect {
   let form=rect_light_form(delta,l.half_width,light_rect_half_height(l));
   factor=ltc_horizon_clip(form,dot(normal,form));
  }
  if factor<=0. || (!reach.rect && dot(delta,material.geometry)<=0.) { continue; }
  if (l.flags&LIGHT_CASTS_SHADOW)!=0u && l.shadow_opacity>SHADOW_OPACITY_CUTOFF {
   let start=p+material.geometry*grid.cell;
   let clearance=max(0.,grid.cell-dot(delta,material.geometry));
   let to_light=(l.position+material.geometry*clearance)-start;
   let seg_len=length(to_light);
   if seg_len>1e-5 {
    factor*=shadow_opacity_visibility(structural_visibility(c,p,material.geometry,to_light/seg_len,seg_len,false,&budget),l.shadow_opacity);
   }
  }
  light+=factor*l.color*reach.attenuation*light_cookie(l,p,material.dx,material.dy);
 }
 let result=emission+light*material.rho;
 store_direct(g,c,cell,f,result*a.a,a.a);
}
