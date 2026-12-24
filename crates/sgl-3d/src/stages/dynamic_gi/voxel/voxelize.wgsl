// Schwarz & Seidel 2010, Fast Parallel Surface and Solid Voxelization
// on GPUs, section 3: plane and three projected edge tests. Compute
// tiles replace rasterization and require no optional GPU features.
fn add_term(i:u32,x:u32){
 let old=atomicAdd(&sums[i],x);
 if old>0xffffffffu-x { atomicAdd(&sums[i+1u],1u); }
}
fn add_term64(i:u32,x:f32){
 let hi=floor(x/4294967296.);
 add_term(i,u32(x-hi*4294967296.));
 if hi>0. { atomicAdd(&sums[i+1u],u32(hi)); }
}
struct VoxelPaint {
 albedo:vec3<f32>, emission:vec3<f32>, both:bool, caster:bool, lit:bool,
}
fn accumulate(i:u32,t:VoxelPaint,w:f32,bounds:vec2<f32>){
 add_term(i,u32(w));
 if t.lit { atomicOr(&sums[i+3u],0x80000000u); }
 let a=vec3<u32>(round(saturate(t.albedo)*w*255.));
 let e=round(clamp(t.emission,vec3(0.),vec3(65408.))*w*256.);
 add_term(i+4u,a.x);
 add_term(i+6u,a.y);
 add_term(i+8u,a.z);
 add_term64(i+10u,e.x);
 add_term64(i+12u,e.y);
 add_term64(i+14u,e.z);
 if any(t.emission>vec3(0.)) {
  add_term(i+16u,u32(w));
  atomicMax(&sums[i+18u],bitcast<u32>(saturate(.5+bounds.y)));
 }else{
  atomicMax(&sums[i+19u],bitcast<u32>(saturate(.5-bounds.x)));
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

// One workgroup per triangle and dirty brick. Each lane owns a column
// in the dominant projection. Its unit square projects to a depth span
// <=2, hence at most four closed cells including both exact endpoints.
// Allow outward roundoff at both ends. Even for large coordinates
// the complete brick is a hard bound, with no truncated last cell.
const COLUMN_CELLS=VOXEL_BRICK;
@compute @workgroup_size(VOXEL_BRICK,VOXEL_BRICK)
fn voxelize(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>){
 let index=id.y+id.z*VOXEL_ROWS;
 if index>=atomicLoad(&jobs.count) { return; }
 let job=jobs.pairs[index];
 let sref=sections.items[job.x];
 let section=scene_source[sref.mesh+SCENE_MESH_SECTIONS]+sref.section*SCENE_SECTION_WORDS;
 if id.x>=(scene_source[section+SCENE_SECTION_TRIANGLES]&~SCENE_SECTION_PAIRED) { return; }
 let first=scene_source[sref.mesh+SCENE_MESH_INDICES]+scene_source[section+SCENE_SECTION_FIRST_INDEX];
 let tri=scene_triangle_at(first+3u*id.x);
 let brick=bricks[job.y];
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
 let n_err=VOXEL_EPS*(abs(e1.yzx)*abs(e2.zxy)+abs(e1.zxy)*abs(e2.yzx));
 let z=select(select(0u,1u,m.y>m.x),2u,m.z>max(m.x,m.y));
 if m[z]==0. { return; }
 let x=(z+1u)%3u;
 let y=(z+2u)%3u;
 var q=vec3(0u);
 q[x]=lane.x;
 q[y]=lane.y;
 // Walk the conservative vertex-AABB depth span rather than dividing
 // by a nearly-cancelled cross product, then test the triangle-plane
 // separating axis using the nearest vertex and cancellation-aware
 // error bound. Hard-capped at COLUMN_CELLS = VOXEL_BRICK.
 let first_cell=max(0.,floor(lo[z]));
 let last_cell=min(f32(VOXEL_BRICK-1u),floor(hi[z]));
 let obj=sref.object;
 let mesh=sref.mesh;
 let normal=select(n,-n,(objects[obj].flags&OBJECT_MIRRORED)!=0u);
 let plane_half=.5*(m.x+m.y+m.z);
 for(var k=0u;k<COLUMN_CELLS;k++){
  let h=first_cell+f32(k);
  if h>last_cell { break; }
  q[z]=u32(h);
  let corner=vec3<f32>(q);
  if any(corner>hi) || any(corner+1.<lo) { continue; }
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
  if min_dist>plane_half+plane_err { continue; }
  if separated(u,v,w) || separated(v,w,u) || separated(w,u,v) { continue; }
  let clip=clipped_area(u,v,w);
  // Project the clipped polygon's interior point onto the dominant
  // plane. Clamp zero-area contact samples back to the triangle.
  let delta=clip.point-u;
  let bary=vec2(cross(delta,c-a)[z],cross(b-a,delta)[z])/n[z];
  let weights=max(vec3(1.-bary.x-bary.y,bary),vec3(0.));
  let blend=weights/dot(weights,vec3(1.));
  let material=scene_material(scene_source[mesh+SCENE_MESH_MATERIAL_WORD]);
  let values=material.values;
  let vertices=vec3(scene_vertex_word(mesh,tri.x),scene_vertex_word(mesh,tri.y),scene_vertex_word(mesh,tri.z));
  let rect=scene_mesh_uv_rect(mesh);
  let uv=array(scene_vertex_uv(vertices.x,rect),scene_vertex_uv(vertices.y,rect),scene_vertex_uv(vertices.z,rect));
  let uv1=array(scene_vertex_uv1(mesh,tri.x),scene_vertex_uv1(mesh,tri.y),scene_vertex_uv1(mesh,tri.z));
  let size=length(n);
  let base_map=voxel_map(material,MATERIAL_SLOT_BASE,material.textures[SCENE_TEXTURE_BASE],uv,uv1,blend,size,true);
  let color=values.base*scene_interpolated_color(vertices,blend)*base_map*object_override_tint(obj);
  if material_cut_out(values,color.a) { continue; }
  let mr=voxel_map(material,MATERIAL_SLOT_METALLIC_ROUGHNESS,material.textures[SCENE_TEXTURE_METALLIC_ROUGHNESS],uv,uv1,blend,size,false);
  let unlit=(values.flags&MATERIAL_UNLIT)!=0u;
  var emission=vec3(0.);
  if ray_emits_into_gi(values.flags,objects[obj].flags) {
   let texel=voxel_map(material,MATERIAL_SLOT_EMISSION,material.textures[SCENE_TEXTURE_EMISSION],uv,uv1,blend,size,true);
   emission=ray_mapped_emission(material,texel.rgb)+object_override_emission(obj);
   if unlit { emission+=color.rgb; }
  }
  let albedo=select(color.rgb*(1.-values.metallic*mr.b),vec3(0.),unlit);
  let t=VoxelPaint(albedo,emission,(values.flags&MATERIAL_DOUBLE_SIDED)!=0u,
                   (material.flags&MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW)==0u,!unlit);
  let base=scratch_base(job.y,q);
  route(base,0u,t,normal.x,clip);
  route(base,1u,t,normal.y,clip);
  route(base,2u,t,normal.z,clip);
 }
}
