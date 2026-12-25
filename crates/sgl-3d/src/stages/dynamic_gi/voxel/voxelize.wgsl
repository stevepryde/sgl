// Schwarz & Seidel 2010, Fast Parallel Surface and Solid Voxelization
// on GPUs, section 3: triangle-parallel plane and projected edge tests
// with a large-triangle 8x8 tile split. Compute tiles replace
// rasterization and require no optional GPU features.
fn add_term(i:u32,x:u32){
 let old=atomicAdd(&sums[i],x);
 if old>0xffffffffu-x { atomicAdd(&sums[i+1u],1u); }
}
fn add_term64(i:u32,x:f32){
 let hi=floor(x/4294967296.);
 let lo=u32(x-hi*4294967296.);
 if lo!=0u { add_term(i,lo); }
 if hi>0. { atomicAdd(&sums[i+1u],u32(hi)); }
}
struct VoxelPaint {
 albedo:vec3<f32>, emission:vec3<f32>, both:bool, caster:bool, lit:bool,
}
fn accumulate(i:u32,t:VoxelPaint,w:f32,bounds:vec2<f32>){
 add_term(i,u32(w));
 if t.lit && (atomicLoad(&sums[i+3u])&0x80000000u)==0u {
  atomicOr(&sums[i+3u],0x80000000u);
 }
 let a=vec3<u32>(round(saturate(t.albedo)*w*255.));
 if a.x!=0u { add_term(i+4u,a.x); }
 if a.y!=0u { add_term(i+6u,a.y); }
 if a.z!=0u { add_term(i+8u,a.z); }
 if any(t.emission>vec3(0.)) {
  let e=round(clamp(t.emission,vec3(0.),vec3(65408.))*w*256.);
  if e.x>0. { add_term64(i+10u,e.x); }
  if e.y>0. { add_term64(i+12u,e.y); }
  if e.z>0. { add_term64(i+14u,e.z); }
  add_term(i+16u,u32(w));
  let depth=bitcast<u32>(saturate(.5+bounds.y));
  if depth>atomicLoad(&sums[i+18u]) { atomicMax(&sums[i+18u],depth); }
 }else{
  let depth=bitcast<u32>(saturate(.5-bounds.x));
  if depth>atomicLoad(&sums[i+19u]) { atomicMax(&sums[i+19u],depth); }
 }
}
fn route(base:u32,axis:u32,t:VoxelPaint,n:f32,clip:Clipped){
 let area=clip.area[axis];
 if n==0. { return; }
 let i=base+2u*axis*VOXEL_SUM_WORDS;
 let w=max(1.,round(saturate(area)*AREA_UNITS));
 if t.caster {
  add_term(i+2u,u32(w));
  add_term(i+VOXEL_SUM_WORDS+2u,u32(w));
 }
 // An edge contact contributes the minimum coverage quantum but no
 // projected area. Its fallback centroid cannot bound a surface depth.
 let bounds=select(vec2(.5,-.5),vec2(clip.lo[axis],clip.hi[axis]),area>0.);
 if t.both || n>0. { accumulate(i,t,w,bounds); }
 if t.both || n<0. { accumulate(i+VOXEL_SUM_WORDS,t,w,-bounds.yx); }
}

// The UV area per square cell in the transformed triangle. Applying
// the binding transform before differencing includes its scale and UV set.
fn voxel_map(m:SceneMaterial,slot:u32,image:u32,uv:array<vec2<f32>,3>,uv1:array<vec2<f32>,3>,b:vec3<f32>,twice_area:f32,srgb:bool)->vec4<f32>{
 if image==0u { return vec4(1.); }
 let a=scene_map_uv(m,slot,uv[0],uv1[0]);
 let u=scene_map_uv(m,slot,uv[1],uv1[1])-a;
 let v=scene_map_uv(m,slot,uv[2],uv1[2])-a;
 let footprint=abs(u.x*v.y-u.y*v.x)/twice_area;
 return scene_sample_map(m.values.map_samplers,image,slot,a+u*b.y+v*b.z,srgb,footprint);
}
fn voxel_position(s:SectionRef,vertex:u32)->vec3<f32>{
 var position=scene_shown_position(s.object,s.mesh,vertex);
 if s.displaced!=0u {
  position=scene_vertex_position(s.displaced+vertex*PACKED_VERTEX_WORDS);
 }
 return (objects[s.object].model*vec4(position,1.)).xyz;
}
// For each edge test the three separating axes edge x coordinate axis.
fn separated(p:vec3<f32>,q:vec3<f32>,other:vec3<f32>)->bool {
 let e=q-p;
 let scale=max(abs(p),max(abs(q),abs(other)));
 let r=.5*(abs(e.yzx)+abs(e.zxy))+VOXEL_EPS*(abs(e.yzx)*scale.zxy+abs(e.zxy)*scale.yzx);
 let a=cross(e,p);
 let b=cross(e,other);
 return any(min(a,b)>r) || any(max(a,b)<-r);
}
// Convex clipping adds at most one vertex per plane to the triangle.
// Two alternating arrays, six planes, at most 6*9+9 visits per cell.
// Contact with no area still conservatively occupies one quantum.
const CLIP_PLANES=6u;
const CLIP_VERTICES=9u;
struct Clipped { area:vec3<f32>, point:vec3<f32>, lo:vec3<f32>, hi:vec3<f32> }
fn clipped_area(a:vec3<f32>,b:vec3<f32>,c:vec3<f32>)->Clipped{
 var poly:array<array<vec3<f32>,CLIP_VERTICES>,2>;
 poly[0][0]=a;
 poly[0][1]=b;
 poly[0][2]=c;
 var count=3u;
 for(var k=0u;k<CLIP_PLANES;k++){
  let src=k%2u;
  let dst=1u-src;
  let axis=k/2u;
  let side=select(1.,-1.,src==1u);
  var prev=poly[src][count-1u];
  var h=.5-side*prev[axis];
  var size=0u;
  for(var j=0u;j<CLIP_VERTICES;j++){
   if j>=count { break; }
   let v=poly[src][j];
   let next=.5-side*v[axis];
   if h*next<0. {
    poly[dst][size]=mix(prev,v,h/(h-next));
    size++;
   }
   if next>=0. {
    poly[dst][size]=v;
    size++;
   }
   prev=v;
   h=next;
  }
  if size<3u || size>CLIP_VERTICES { return Clipped(); }
  count=size;
 }
 var area=vec3(0.);
 var point=poly[0][0]+poly[0][1];
 var lo=min(poly[0][0],poly[0][1]);
 var hi=max(poly[0][0],poly[0][1]);
 for(var j=2u;j<CLIP_VERTICES;j++){
  if j>=count { break; }
  point+=poly[0][j];
  lo=min(lo,poly[0][j]);
  hi=max(hi,poly[0][j]);
  area+=cross(poly[0][j-1u]-poly[0][0],poly[0][j]-poly[0][0]);
 }
 return Clipped(.5*abs(area),point/f32(count),lo,hi);
}

struct TriInfo {
 loaded:bool,
 material:SceneMaterial,
 vertices:vec3<u32>,
 uv:array<vec2<f32>,3>,
 uv1:array<vec2<f32>,3>,
 size:f32,
 tint:vec4<f32>,
 override_emission:vec3<f32>,
 unlit:bool,
 emits:bool,
 both:bool,
 caster:bool,
}
fn load_tri_info(obj:u32,mesh:u32,tri:vec3<u32>,n:vec3<f32>)->TriInfo {
 let material=scene_material(scene_source[mesh+SCENE_MESH_MATERIAL_WORD]);
 let values=material.values;
 let vertices=vec3(scene_vertex_word(mesh,tri.x),scene_vertex_word(mesh,tri.y),scene_vertex_word(mesh,tri.z));
 let rect=scene_mesh_uv_rect(mesh);
 let uv=array(scene_vertex_uv(vertices.x,rect),scene_vertex_uv(vertices.y,rect),scene_vertex_uv(vertices.z,rect));
 let uv1=array(scene_vertex_uv1(mesh,tri.x),scene_vertex_uv1(mesh,tri.y),scene_vertex_uv1(mesh,tri.z));
 return TriInfo(
  true,
  material,
  vertices,
  uv,
  uv1,
  length(n),
  object_override_tint(obj),
  object_override_emission(obj),
  (values.flags&MATERIAL_UNLIT)!=0u,
  ray_emits_into_gi(values.flags,objects[obj].flags),
  (values.flags&MATERIAL_DOUBLE_SIDED)!=0u,
  (material.flags&MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW)==0u,
 );
}
fn voxelize_cell(
 brick_idx:u32,
 q:vec3<u32>,
 a:vec3<f32>,
 b:vec3<f32>,
 c:vec3<f32>,
 lo:vec3<f32>,
 hi:vec3<f32>,
 n:vec3<f32>,
 m:vec3<f32>,
 n_err:vec3<f32>,
 normal:vec3<f32>,
 plane_half:f32,
 z:u32,
 obj:u32,
 mesh:u32,
 tri:vec3<u32>,
 info:ptr<function,TriInfo>,
){
 let corner=vec3<f32>(q);
 if any(corner>hi) || any(corner+1.<lo) { return; }
 let p=corner+.5;
 let u=a-p;
 let v=b-p;
 let w=c-p;
 let du=abs(dot(n,u));
 let dv=abs(dot(n,v));
 let dw=abs(dot(n,w));
 let min_dist=min(du,min(dv,dw));
 let nearest=select(select(w,v,dv<=dw),u,du<=min(dv,dw));
 let plane_err=dot(n_err,abs(nearest)+vec3(.5))+VOXEL_EPS*dot(m,abs(nearest));
 if min_dist>plane_half+plane_err { return; }
 if separated(u,v,w) || separated(v,w,u) || separated(w,u,v) { return; }
 if !(*info).loaded {
  *info=load_tri_info(obj,mesh,tri,n);
 }
 let clip=clipped_area(u,v,w);
 // Project the clipped polygon's interior point onto the dominant
 // plane. Clamp zero-area contact samples back to the triangle.
 let delta=clip.point-u;
 let bary=vec2(cross(delta,c-a)[z],cross(b-a,delta)[z])/n[z];
 let weights=max(vec3(1.-bary.x-bary.y,bary),vec3(0.));
 let blend=weights/dot(weights,vec3(1.));
 let material=(*info).material;
 let values=material.values;
 let base_map=voxel_map(material,MATERIAL_SLOT_BASE,material.textures[SCENE_TEXTURE_BASE],(*info).uv,(*info).uv1,blend,(*info).size,true);
 let color=values.base*scene_interpolated_color((*info).vertices,blend)*base_map*(*info).tint;
 if material_cut_out(values,color.a) { return; }
 let mr=voxel_map(material,MATERIAL_SLOT_METALLIC_ROUGHNESS,material.textures[SCENE_TEXTURE_METALLIC_ROUGHNESS],(*info).uv,(*info).uv1,blend,(*info).size,false);
 var emission=vec3(0.);
 if (*info).emits {
  let texel=voxel_map(material,MATERIAL_SLOT_EMISSION,material.textures[SCENE_TEXTURE_EMISSION],(*info).uv,(*info).uv1,blend,(*info).size,true);
  emission=ray_mapped_emission(material,texel.rgb)+(*info).override_emission;
  if (*info).unlit { emission+=color.rgb; }
 }
 let albedo=select(color.rgb*(1.-values.metallic*mr.b),vec3(0.),(*info).unlit);
 let t=VoxelPaint(albedo,emission,(*info).both,(*info).caster,!(*info).unlit);
 let base=scratch_base(brick_idx,q);
 route(base,0u,t,normal.x,clip);
 route(base,1u,t,normal.y,clip);
 route(base,2u,t,normal.z,clip);
}

// One thread per triangle in a 64-triangle section chunk. Small triangles
// (<=16 columns in the dominant plane) voxelize inline; larger triangles
// append to `large_jobs` for 8x8 workgroup parallelization, falling back
// inline if the fixed buffer is full.
const COLUMN_CELLS=VOXEL_BRICK;
const SMALL_TRI_COLS=16u;
const MAX_BRICK_COLS=VOXEL_BRICK*VOXEL_BRICK;
@compute @workgroup_size(VOXEL_TRI_GROUP)
fn voxelize(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>){
 let index=id.x+id.y*VOXEL_ROWS;
 if index>=atomicLoad(&jobs.count) { return; }
 let job=jobs.pairs[index];
 let sref_idx=job.x;
 let brick_idx=job.y&255u;
 let tri_idx=(job.y>>8u)+lane.x;
 let sref=sections.items[sref_idx];
 let section=scene_source[sref.mesh+SCENE_MESH_SECTIONS]+sref.section*SCENE_SECTION_WORDS;
 if tri_idx>=(scene_source[section+SCENE_SECTION_TRIANGLES]&~SCENE_SECTION_PAIRED) { return; }
 let first=scene_source[sref.mesh+SCENE_MESH_INDICES]+scene_source[section+SCENE_SECTION_FIRST_INDEX];
 let tri=scene_triangle_at(first+3u*tri_idx);
 let brick=bricks[brick_idx];
 let g=grid.cascades[brick.cascade];
 let a=(voxel_position(sref,tri.x)-g.origin)/g.cell-vec3<f32>(brick.base);
 let b=(voxel_position(sref,tri.y)-g.origin)/g.cell-vec3<f32>(brick.base);
 let c=(voxel_position(sref,tri.z)-g.origin)/g.cell-vec3<f32>(brick.base);
 let scale=max(abs(a),max(abs(b),abs(c)))+vec3(f32(grid.n));
 let lo=min(a,min(b,c))-VOXEL_EPS*scale;
 let hi=max(a,max(b,c))+VOXEL_EPS*scale;
 if any(hi<vec3(0.)) || any(lo>vec3(f32(VOXEL_BRICK))) { return; }
 let e1=b-a;
 let e2=c-a;
 let n=cross(e1,e2);
 let m=abs(n);
 let z=select(select(0u,1u,m.y>m.x),2u,m.z>max(m.x,m.y));
 if m[z]==0. { return; }
 let x=(z+1u)%3u;
 let y=(z+2u)%3u;
 let max_cell=f32(VOXEL_BRICK-1u);
 let min_x_f=max(0.,ceil(lo[x]-1.));
 let max_x_f=min(max_cell,floor(hi[x]));
 let min_y_f=max(0.,ceil(lo[y]-1.));
 let max_y_f=min(max_cell,floor(hi[y]));
 let first_cell=max(0.,floor(lo[z]));
 let last_cell=min(max_cell,floor(hi[z]));
 if min_x_f>max_x_f || min_y_f>max_y_f || first_cell>last_cell { return; }
 let min_x=u32(min_x_f);
 let max_x=u32(max_x_f);
 let min_y=u32(min_y_f);
 let max_y=u32(max_y_f);
 let nx=max_x-min_x+1u;
 let cols=nx*(max_y-min_y+1u);
 let n_err=VOXEL_EPS*(abs(e1.yzx)*abs(e2.zxy)+abs(e1.zxy)*abs(e2.yzx));
 let obj=sref.object;
 let mesh=sref.mesh;
 let normal=select(n,-n,(objects[obj].flags&OBJECT_MIRRORED)!=0u);
 let plane_half=.5*(m.x+m.y+m.z);
 var info=TriInfo();
 if cols<=SMALL_TRI_COLS {
  for(var col=0u;col<SMALL_TRI_COLS;col++){
   if col>=cols { break; }
   var q=vec3(0u);
   q[x]=min_x+col%nx;
   q[y]=min_y+col/nx;
   for(var k=0u;k<COLUMN_CELLS;k++){
    let h=first_cell+f32(k);
    if h>last_cell { break; }
    q[z]=u32(h);
    voxelize_cell(brick_idx,q,a,b,c,lo,hi,n,m,n_err,normal,plane_half,z,obj,mesh,tri,&info);
   }
  }
  return;
 }
 let slot=atomicAdd(&large_jobs.count,1u);
 if slot<LARGE_JOB_CAPACITY {
  large_jobs.pairs[slot]=vec2(sref_idx,brick_idx|(tri_idx<<8u));
  return;
 }
 // Overflow fallback: complete the remaining columns inline within hard cap.
 for(var col=0u;col<MAX_BRICK_COLS;col++){
  if col>=cols { break; }
  var q=vec3(0u);
  q[x]=min_x+col%nx;
  q[y]=min_y+col/nx;
  for(var k=0u;k<COLUMN_CELLS;k++){
   let h=first_cell+f32(k);
   if h>last_cell { break; }
   q[z]=u32(h);
   voxelize_cell(brick_idx,q,a,b,c,lo,hi,n,m,n_err,normal,plane_half,z,obj,mesh,tri,&info);
  }
 }
}

// One 8x8 workgroup per large triangle/brick pair. Lane (0,0) transforms
// the triangle once into workgroup shared memory; each lane owns one
// dominant-plane column inside the triangle's clamped 2D footprint.
var<workgroup> wg_a:vec3<f32>;
var<workgroup> wg_b:vec3<f32>;
var<workgroup> wg_c:vec3<f32>;
var<workgroup> wg_lo:vec3<f32>;
var<workgroup> wg_hi:vec3<f32>;
var<workgroup> wg_n:vec3<f32>;
var<workgroup> wg_m:vec3<f32>;
var<workgroup> wg_n_err:vec3<f32>;
var<workgroup> wg_normal:vec3<f32>;
var<workgroup> wg_tri:vec3<u32>;
var<workgroup> wg_obj:u32;
var<workgroup> wg_mesh:u32;
var<workgroup> wg_brick:u32;
var<workgroup> wg_z:u32;
var<workgroup> wg_min_x:u32;
var<workgroup> wg_max_x:u32;
var<workgroup> wg_min_y:u32;
var<workgroup> wg_max_y:u32;
var<workgroup> wg_first_cell:f32;
var<workgroup> wg_last_cell:f32;
var<workgroup> wg_plane_half:f32;
var<workgroup> wg_skip:u32;
@compute @workgroup_size(VOXEL_BRICK,VOXEL_BRICK)
fn voxelize_large(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>){
 let index=id.x+id.y*VOXEL_ROWS;
 if lane.x==0u && lane.y==0u {
  let limit=min(atomicLoad(&large_jobs.count),LARGE_JOB_CAPACITY);
  if index>=limit {
   wg_skip=1u;
  } else {
   let job=large_jobs.pairs[index];
   let sref=sections.items[job.x];
   let brick_idx=job.y&255u;
   let tri_idx=job.y>>8u;
   let section=scene_source[sref.mesh+SCENE_MESH_SECTIONS]+sref.section*SCENE_SECTION_WORDS;
   let first=scene_source[sref.mesh+SCENE_MESH_INDICES]+scene_source[section+SCENE_SECTION_FIRST_INDEX];
   let tri=scene_triangle_at(first+3u*tri_idx);
   let brick=bricks[brick_idx];
   let g=grid.cascades[brick.cascade];
   let a=(voxel_position(sref,tri.x)-g.origin)/g.cell-vec3<f32>(brick.base);
   let b=(voxel_position(sref,tri.y)-g.origin)/g.cell-vec3<f32>(brick.base);
   let c=(voxel_position(sref,tri.z)-g.origin)/g.cell-vec3<f32>(brick.base);
   let scale=max(abs(a),max(abs(b),abs(c)))+vec3(f32(grid.n));
   let lo=min(a,min(b,c))-VOXEL_EPS*scale;
   let hi=max(a,max(b,c))+VOXEL_EPS*scale;
   let e1=b-a;
   let e2=c-a;
   let n=cross(e1,e2);
   let m=abs(n);
   let z=select(select(0u,1u,m.y>m.x),2u,m.z>max(m.x,m.y));
   let x=(z+1u)%3u;
   let y=(z+2u)%3u;
   let max_cell=f32(VOXEL_BRICK-1u);
   let min_x_f=max(0.,ceil(lo[x]-1.));
   let max_x_f=min(max_cell,floor(hi[x]));
   let min_y_f=max(0.,ceil(lo[y]-1.));
   let max_y_f=min(max_cell,floor(hi[y]));
   let first_cell=max(0.,floor(lo[z]));
   let last_cell=min(max_cell,floor(hi[z]));
   wg_skip=select(0u,1u,m[z]==0. || min_x_f>max_x_f || min_y_f>max_y_f || first_cell>last_cell);
   wg_a=a;
   wg_b=b;
   wg_c=c;
   wg_lo=lo;
   wg_hi=hi;
   wg_n=n;
   wg_m=m;
   wg_n_err=VOXEL_EPS*(abs(e1.yzx)*abs(e2.zxy)+abs(e1.zxy)*abs(e2.yzx));
   wg_normal=select(n,-n,(objects[sref.object].flags&OBJECT_MIRRORED)!=0u);
   wg_tri=tri;
   wg_obj=sref.object;
   wg_mesh=sref.mesh;
   wg_brick=brick_idx;
   wg_z=z;
   wg_min_x=u32(min_x_f);
   wg_max_x=u32(max_x_f);
   wg_min_y=u32(min_y_f);
   wg_max_y=u32(max_y_f);
   wg_first_cell=first_cell;
   wg_last_cell=last_cell;
   wg_plane_half=.5*(m.x+m.y+m.z);
  }
 }
 workgroupBarrier();
 if wg_skip!=0u || lane.x<wg_min_x || lane.x>wg_max_x || lane.y<wg_min_y || lane.y>wg_max_y {
  return;
 }
 let z=wg_z;
 let x=(z+1u)%3u;
 let y=(z+2u)%3u;
 var q=vec3(0u);
 q[x]=lane.x;
 q[y]=lane.y;
 var info=TriInfo();
 for(var k=0u;k<COLUMN_CELLS;k++){
  let h=wg_first_cell+f32(k);
  if h>wg_last_cell { break; }
  q[z]=u32(h);
  voxelize_cell(wg_brick,q,wg_a,wg_b,wg_c,wg_lo,wg_hi,wg_n,wg_m,wg_n_err,wg_normal,wg_plane_half,z,wg_obj,wg_mesh,wg_tri,&info);
 }
}
