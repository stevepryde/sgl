// Cone quadrature and footprint march adapted from Godot ed1daf0 (MIT),
// servers/rendering/renderer_rd/shaders/environment/{gi,voxel_gi}.glsl.
// Signed slices and L1 normalization after Wicked Engine 4323a33 (MIT),
// WickedEngine/shaders/{voxelConeTracingHF.hlsli,vxgi_temporalCS.hlsl}.
// Crassin et al. 2011, Interactive Indirect Illumination Using Voxel Cone
// Tracing. Premultiplied rgb, opacity in a. No frame phase or light history.

const VOXEL_LAST_MIP=3u;
fn voxel_level(atlas:texture_3d<f32>,linear:sampler,c:u32,uvw:vec3<f32>,d:vec3<f32>,level:u32,axial:vec3<f32>)->vec4<f32> {
 // Clamp at this mip so neighbouring signs and cascades cannot bleed.
 let dims=vec3<f32>(textureDimensions(atlas,level));
 let side=dims.z;
 let p=clamp(uvw*side,vec3(.5),vec3(side-.5))+vec3(0.,side*f32(c),0.);
 let f=vec3(0.,2.,4.)+select(vec3(0.),vec3(1.),d>vec3(0.));
 let w=abs(d);
 let q=clamp(axial*side,vec3(.5),vec3(side-.5))+vec3(0.,side*f32(c),0.);
 let a=textureSampleLevel(atlas,linear,(vec3(q.x,p.y,p.z)+vec3(side*f.x,0.,0.))/dims,f32(level));
 let b=textureSampleLevel(atlas,linear,(vec3(p.x,q.y,p.z)+vec3(side*f.y,0.,0.))/dims,f32(level));
 let z=textureSampleLevel(atlas,linear,(vec3(p.xy,q.z)+vec3(side*f.z,0.,0.))/dims,f32(level));
 // A sheet covers its projected footprint even when the other axes
 // are empty. Blend the premultiplied colours over occupied area only.
 let opacity=vec3(a.a,b.a,z.a);
 let projected=opacity*saturate(2.*w);
 let alpha=max(projected.x,max(projected.y,projected.z));
 let weight=w/max(w.x,max(w.y,w.z));
 let area=dot(opacity,weight);
 let rgb=(a.rgb*weight.x+b.rgb*weight.y+z.rgb*weight.z)*(alpha/max(area,1e-20));
 return vec4(rgb,alpha);
}

// Advance the signed axis by one footprint from the biased origin.
// The next footprint doubles in width. Its near half overlaps this
// one instead of skipping past a one-cell sheet. Lift the transverse
// footprint along the geometric normal, allowing half a cell for the
// receiver, so broad cones cannot reach around the back of a wall.
struct VoxelTap { value:vec4<f32>, share:f32 }
fn voxel_axial(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,c:u32,p:vec3<f32>,d:vec3<f32>,travel:f32,geometry:vec3<f32>,bias:f32,level:u32)->VoxelTap{
 let grid=g.cascades[c];
 // Sub-cell steps would repeatedly composite the first coarse texel
 // and amplify changes as an object crosses its boundary.
 if travel<grid.cell { return VoxelTap(vec4(0.),voxel_share(g,voxel_radius(g,p),grid.cell)); }
 let pitch=grid.cell*f32(1u<<level);
 let q=p+sign(d)*max(vec3(0.),vec3(pitch)-abs(d)*travel);
 let centre=p+geometry*max(0.,pitch-.5*grid.cell-dot(d,geometry)*travel);
 let share=voxel_share(g,max(voxel_radius(g,centre),voxel_radius(g,q))+select(0.,2.*grid.cell,level==VOXEL_LAST_MIP),grid.cell);
 if share==0. { return VoxelTap(vec4(0.),0.); }
 let side=grid.cell*f32(g.n);
 let value=voxel_level(atlas,linear,c,(centre-grid.origin)/side,d,level,(q-grid.origin)/side);
 // Check the near half of the footprint along the receiver's strongest
 // axis at the cone ray's midpoint (0.5 * travel). Filtering through depth
 // can give a solid sheet fractional opacity, even though it spans the
 // entire transverse footprint; evaluating at the midpoint avoids sampling
 // ceilings overhead behind oblique cones in covered galleries.
 let n=abs(geometry);
 let axis=select(select(2u,1u,n.y>=n.z),0u,n.x>=max(n.y,n.z));
 if d[axis]*geometry[axis]<=0. { return VoxelTap(share*value,share); }
 let facing=sign(d[axis]);
 let start=(p[axis]-travel*d[axis]-grid.origin[axis])/pitch;
 var probe=p-.5*travel*d;
 probe[axis]=q[axis]-facing*.5*pitch;
 let dims=vec3<f32>(textureDimensions(atlas,level));
 let z=dims.z;
 var texel=clamp((probe-grid.origin)/pitch,vec3(.5),vec3(z-.5));
 texel[axis]=floor(texel[axis])+.5;
 let offset=z*vec3(f32(2u*axis+u32(facing>0.)),f32(c),0.);
 // The normal bias advances this axis by exactly one receiver cell.
 // A double-sided receiver on a cell boundary occupies both neighbours.
 let clear=facing*(texel[axis]-start)+bias/pitch>.5+1e-5;
 var cover=select(vec4(0.),textureSampleLevel(atlas,linear,(texel+offset)/dims,f32(level)),clear);
 // If the overlap spans at most one base cell, include both layers
 // straddling its edge in depth order before widening the cone.
 if level<2u {
  texel[axis]=clamp(texel[axis]+facing,.5,z-.5);
  cover=voxel_over(cover,textureSampleLevel(atlas,linear,(texel+offset)/dims,f32(level)));
 }
 // Enforce opaque near-half coverage when blocking open sky or brighter
 // light behind it; never inflate a finite bright emitter's premultiplied
 // radiance or perturb a uniform white furnace where the near layer already
 // matches the tap's radiance.
 let v_rad=value.rgb/max(1e-20,value.a);
 let c_rad=cover.rgb/max(.5,cover.a);
 let v_peak=max(v_rad.x,max(v_rad.y,v_rad.z));
 let c_peak=max(c_rad.x,max(c_rad.y,c_rad.z));
 let dark_blocker=select(1.,1.-smoothstep(.8,.98,c_peak/max(1e-6,v_peak)),value.a>1e-4 && c_peak>1e-4);
 let weight=smoothstep(.5,.95,cover.a)*dark_blocker;
 let occluded=vec4(min(v_rad,c_rad),1.);
 return VoxelTap(share*mix(value,occluded,weight),share);
}

fn voxel_radius(g:VoxelGiUniform,p:vec3<f32>)->f32 {
 let v=abs(p-g.eye);
 return max(v.x,max(v.y,v.z));
}
fn voxel_share(g:VoxelGiUniform,r:f32,cell:f32)->f32 {
 // Four cells of snap, two of filter support (four at mip 3), then a two-cell fade.
 let end=.5*f32(g.n-VOXEL_BRICK)-2.;
 return 1.-smoothstep(end-2.,end,r/cell);
}
fn voxel_sample(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,p:vec3<f32>,d:vec3<f32>,diameter:f32,travel:f32,geometry:vec3<f32>,bias:f32)->vec4<f32> {
 // Pick the first grid with room for this footprint. The next grid
 // is only needed across the two-cell coverage transition.
 let end=.5*f32(g.n-VOXEL_BRICK)-2.;
 let r=voxel_radius(g,p);
 let base=g.cascades[0].cell;
 let mip=u32(max(0.,round(log2(diameter/base))));
 let extent=max(r/end,base*f32(1u<<min(mip,VOXEL_LAST_MIP+g.count-1u))*.25);
 let c=min(g.count-1u,u32(extent>base)+u32(extent>2.*base)+u32(extent>4.*base));
 let level=min(VOXEL_LAST_MIP,max(c,mip)-c);
 let a=voxel_axial(atlas,linear,g,c,p,d,travel,geometry,bias,level);
 if a.share>=1. || c+1u>=g.count { return a.value; }
 let b=voxel_axial(atlas,linear,g,c+1u,p,d,travel,geometry,bias,max(level,1u)-1u);
 return a.value+(1.-a.share)*b.value;
}
fn voxel_pitch(g:VoxelGiUniform,p:vec3<f32>)->f32 {
 let r=voxel_radius(g,p);
 var cell=g.cascades[0].cell;
 for(var i=1u;i<VOXEL_CASCADES;i++){
  if i>=g.count { break; }
  let prev=g.cascades[i-1u].cell;
  cell+=prev*(1.-voxel_share(g,r,prev));
 }
 return cell;
}

// Anchor the dyadic sequence to the finest pitch so the chosen mip
// never jumps as a receiver moves through a cascade fade. High reaches
// the widest footprint in seven steps and takes one more at that width.
// Leave unvisited space transparent at the work limit.
const VOXEL_STEPS=8u;
const VOXEL_CONES=6u;
fn voxel_march(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,start:vec3<f32>,d:vec3<f32>,geometry:vec3<f32>,bias:f32)->vec4<f32>{
 let width=g.cascades[g.count-1u].cell*f32(1u<<VOXEL_LAST_MIP);
 var dist=g.cascades[0].cell;
 var value=vec4(0.);
 for(var i=0u;i<VOXEL_STEPS;i++){
  if i>=g.steps || value.a>=1. { break; }
  let diameter=min(width,dist);
  let p=start+d*dist;
  let tap=voxel_sample(atlas,linear,g,p,d,diameter,dist,geometry,bias);
  value=voxel_over(value,tap);
  dist+=diameter;
 }
 return value;
}

fn voxel_start(p:vec3<f32>,geometry:vec3<f32>,cell:f32)->vec3<f32> {
 // At least one component moves a whole cell even on a space diagonal.
 let m=abs(geometry);
 return p+geometry*(cell/max(max(m.x,m.y),m.z));
}
fn voxel_basis(n:vec3<f32>)->mat3x3<f32>{
 let axis=select(vec3(0.,1.,0.),vec3(1.,0.,0.),abs(n.y)>.99);
 let t=normalize(cross(axis,n));
 return mat3x3(t,cross(n,t),n);
}
const VOXEL_FOUR=array(vec3(.707107,0.,.707107),vec3(0.,.707107,.707107),
                       vec3(-.707107,0.,.707107),vec3(0.,-.707107,.707107));
// Irradiance / pi and occluded fraction, for adding the diffuse sky
// projection on the escaping fraction. The cosine is already in the weights.
fn voxel_diffuse(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,p:vec3<f32>,n:vec3<f32>,geometry:vec3<f32>)->vec4<f32>{
 // Orient the ring symmetrically about projected world up. A wall
 // then sees the floor directly below it and on both sides.
 let six=array(vec3(0.,0.,1.),vec3(0.,-.866025,.5),vec3(.823639,-.267617,.5),
               vec3(.509037,.700629,.5),vec3(-.509037,.700629,.5),vec3(-.823639,-.267617,.5));
 let basis=voxel_basis(n);
 let cell=voxel_pitch(g,p);
 let start=voxel_start(p,geometry,cell);
 var light=vec4(0.);
 for(var i=0u;i<VOXEL_CONES;i++){
  if i>=g.cones { break; }
  var dir=six[i];
  // Integer twentieths avoid cumulative roundoff in the unit furnace.
  var weight=select(3.,5.,i==0u);

  if g.cones==4u {
   dir=VOXEL_FOUR[i];
   weight=5.;
  }
  light+=weight*voxel_march(atlas,linear,g,start,normalize(basis*dir),geometry,cell);
 }
 return light/20.;
}

// Amanatides & Woo grid walk. Sample each crossed cell once, without
// axial interpolation. Carry distance into the next coarser grid at
// the exit plane. At most 3*48 cell crossings and one grid exit per
// cascade. Return accumulated visibility on exhaustion.
const SKY_CROSSINGS=VOXEL_CASCADES*(3u*48u+1u);
fn voxel_sky_ray(atlas:texture_3d<f32>,g:VoxelGiUniform,receiver:vec3<f32>,geometry:vec3<f32>,start:vec3<f32>,d:vec3<f32>)->f32{
 let n=i32(g.n);
 let step=vec3<i32>(sign(d));
 let face=vec3(0,2,4)+select(vec3(0),vec3(1),d>vec3(0.));
 let inv=1./max(abs(d),vec3(1e-20));
 let geom_axis=max(max(abs(geometry.x),abs(geometry.y)),abs(geometry.z));
 var visibility=1.;
 var origin=start;
 var distance=0.;
 var c=0u;
 var cell=vec3(0);
 var q=vec3(0.);
 var enter=true;
 var checked_block=vec3(-1);
 for(var i=0u;i<SKY_CROSSINGS;i++){
  if c>=g.count { break; }
  let grid=g.cascades[c];
  if enter {
   let raw=origin+d*distance;
   // Clear at least one cell of the entered cascade along the geometric
   // normal so a grazing ray cannot re-enter a double-sided floor voxel
   // on handover to a coarser cascade.
   let min_lift=grid.cell/geom_axis;
   let lift=max(0.,min_lift-dot(raw-receiver,geometry));
   origin=raw+geometry*lift;
   distance=0.;
   q=(origin-grid.origin)/grid.cell;
   cell=vec3<i32>(select(floor(q),ceil(q)-1.,d<vec3(0.)));
   enter=false;
   checked_block=vec3(-1);
  }
  if any(cell<vec3(0)) || any(cell>=vec3(n)) {
   c++;
   enter=true;
   continue;
  }
  // Measure every crossing from the same grid entry. Incremental
  // floating-point additions can reassociate differently across skips.
  let edge=cell+max(step,vec3(0));
  let stride=select(vec3(1e30),inv*grid.cell,step!=vec3(0));
  let next=select(vec3(1e30),abs(vec3<f32>(edge)-q)*stride,step!=vec3(0));
  let p=cell+vec3(0,n*i32(c),0);
  let block=p>>vec3(2u);
  if any(checked_block!=block) {
   checked_block=block;
   // Each mip-4 byte names eight occupied mip-3 regions. Skip
   // four-cell sub-blocks to preserve the exact DDA crossing order.
   let bits=u32(textureLoad(atlas,block>>vec3(2u),i32(VOXEL_LAST_MIP+1u)).a);
   let low=vec3<u32>(block>>vec3(1u))&vec3(1u);
   let bit=low.x+2u*low.y+4u*low.z;
   if (bits&(1u<<bit))==0u {
    // The exit is at most four crossings away on each moving axis.
    let b=abs(vec3<f32>(edge+step)-q)*stride;
    let h=abs(vec3<f32>(edge+2*step)-q)*stride;
    let last=abs(vec3<f32>(edge+3*step)-q)*stride;
    let lane=cell&vec3(3);
    let left=select(lane,vec3(3)-lane,step>vec3(0));
    let exit=select(select(next,b,left>vec3(0)),select(h,last,left>vec3(2)),left>vec3(1));
    let travel=select(vec3(1e30),exit,step!=vec3(0));
    distance=min(travel.x,min(travel.y,travel.z));
    let t=vec3(distance);
    let count=vec3<i32>(next<=t)+vec3<i32>(b<=t)+vec3<i32>(h<=t)+vec3<i32>(last<=t);
    cell+=step*count;
    continue;
   }
  }
  // A single opaque signed face blocks the ray from that side.
  // A zero component is tangent and must not see a parallel floor.
  var opacity=0.;
  if step.x!=0 { opacity=textureLoad(atlas,p+vec3(face.x*n,0,0),0).a; }
  if step.y!=0 { opacity=max(opacity,textureLoad(atlas,p+vec3(face.y*n,0,0),0).a); }
  if step.z!=0 { opacity=max(opacity,textureLoad(atlas,p+vec3(face.z*n,0,0),0).a); }
  visibility*=1.-opacity;
  if visibility<=0. { return 0.; }
  distance=min(next.x,min(next.y,next.z));
  let crossed=next<=vec3(distance);
  cell+=select(vec3(0),step,crossed);
 }
 return visibility;
}

// Glossy specular sky occlusion cone. Smoothly integrates visibility
// over the GGX lobe aperture (tan half-angle = alpha) so normal-mapped
// rough surfaces never snap discontinuously across voxel boundaries.
// At most SKY_CONE_STEPS taps; unvisited space stays transparent.
const SKY_CONE_STEPS=32u;
fn voxel_sky_cone_tap(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,c:u32,receiver:vec3<f32>,p:vec3<f32>,d:vec3<f32>,geometry:vec3<f32>,cone_alpha:f32,level:u32)->vec2<f32> {
 let grid=g.cascades[c];
 let side=grid.cell*f32(g.n);
 let inside=all(p>=grid.origin) && all(p<grid.origin+vec3(side));
 if !inside { return vec2(0.); }
 var share=1.;
 if c+1u<g.count {
  let limit=.5*f32(g.n);
  let r=voxel_radius(g,p)/grid.cell;
  share=1.-smoothstep(limit-2.,limit,r);
  if share==0. { return vec2(0.); }
 }
 // Keep the sample's normal-axis coordinate clear of the receiver's own
 // mip cell so grazing glossy cones never self-occlude on an opaque floor,
 // while snapping the axial coordinate to its texel centre so one-cell
 // shells never dilute along depth.
 let dims=vec3<f32>(textureDimensions(atlas,level));
 let s=dims.z;
 var coord=((p-grid.origin)/side)*s;
 let n=abs(geometry);
 let g_axis=select(select(2u,1u,n.y>=n.z),0u,n.x>=max(n.y,n.z));
 let r_cell=floor(((receiver[g_axis]-grid.origin[g_axis])/side)*s);
 if geometry[g_axis]>0. {
  coord[g_axis]=max(coord[g_axis],r_cell+1.5);
 } else {
  coord[g_axis]=min(coord[g_axis],r_cell-.5);
 }
 let ax=clamp(floor(coord)+.5,vec3(.5),vec3(s-.5))+vec3(0.,s*f32(c),0.);
 let uvw=select(clamp(coord,vec3(.5),vec3(s-.5))+vec3(0.,s*f32(c),0.),ax,level==0u);
 let f=vec3(0.,2.,4.)+select(vec3(0.),vec3(1.),d>vec3(0.));
 let a=textureSampleLevel(atlas,linear,(vec3(ax.x,uvw.y,uvw.z)+vec3(s*f.x,0.,0.))/dims,f32(level)).a;
 let b=textureSampleLevel(atlas,linear,(vec3(uvw.x,ax.y,uvw.z)+vec3(s*f.y,0.,0.))/dims,f32(level)).a;
 let z=textureSampleLevel(atlas,linear,(vec3(uvw.xy,ax.z)+vec3(s*f.z,0.,0.))/dims,f32(level)).a;
 let projected=vec3(a,b,z)*smoothstep(vec3(0.),vec3(.05),abs(d)+vec3(cone_alpha));
 let alpha=saturate(projected.x+projected.y+projected.z);
 return vec2(share*alpha,share);
}
fn voxel_sky_cone(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,receiver:vec3<f32>,geometry:vec3<f32>,start:vec3<f32>,d:vec3<f32>,alpha:f32)->f32 {
 let base=g.cascades[0].cell;
 let outer=g.cascades[g.count-1u];
 let max_dist=outer.cell*f32(g.n)*1.732051;
 let limit=.5*f32(g.n);
 let aperture=2.*alpha;
 var dist=0.;
 var opacity=0.;
 for(var i=0u;i<SKY_CONE_STEPS;i++){
  if opacity>=1. || dist>max_dist { break; }
  let p=start+d*dist;
  let r=voxel_radius(g,p);
  let c_r=u32(r>=limit*base)+u32(r>=2.*limit*base)+u32(r>=4.*limit*base);
  let c=min(g.count-1u,c_r);
  let min_cell=g.cascades[c].cell;
  let max_cell=min_cell*f32(1u<<VOXEL_LAST_MIP);
  let diameter=clamp(aperture*dist,min_cell,max_cell);
  let mip=u32(max(0.,round(log2(diameter/min_cell))));
  let level=min(VOXEL_LAST_MIP,mip);
  let a=voxel_sky_cone_tap(atlas,linear,g,c,receiver,p,d,geometry,alpha,level);
  var tap=a.x;
  if a.y<1. && c+1u<g.count {
   let b=voxel_sky_cone_tap(atlas,linear,g,c+1u,receiver,p,d,geometry,alpha,max(level,1u)-1u);
   tap+=(1.-a.y)*b.x;
  }
  opacity=opacity+(1.-opacity)*tap;
  dist+=max(min_cell,.5*diameter);
 }
 return 1.-saturate(opacity);
}

// Mirrors trace an exact mip-0 DDA ray; rougher surfaces trace a
// roughness-matched glossy cone so normal-mapped materials integrate
// sky occlusion smoothly across edges.
fn voxel_sky(atlas:texture_3d<f32>,linear:sampler,g:VoxelGiUniform,p:vec3<f32>,geometry:vec3<f32>,sky:vec4<f32>)->f32{
 let cell=voxel_pitch(g,p);
 let start=voxel_start(p,geometry,cell);
 if sky.w<=1e-4 {
  return voxel_sky_ray(atlas,g,p,geometry,start,sky.xyz);
 }
 return voxel_sky_cone(atlas,linear,g,p,geometry,start,sky.xyz,sky.w);
}
