// Crassin et al. 2011, Interactive Indirect Illumination Using Voxel
// Cone Tracing, directional pre-integration. Signed-axis layout after
// Wicked Engine 4323a33 (MIT), WickedEngine/shaders/vxgi_temporalCS.hlsl.
@group(0) @binding(0) var<uniform> grid:VoxelGiUniform;
@group(0) @binding(1) var<storage,read> surfaces:array<VoxelSurface>;
@group(0) @binding(2) var output_mip:texture_storage_3d<rgba16float,write>;
@group(0) @binding(3) var input_mip:texture_3d<f32>;
@group(0) @binding(7) var<storage,read> direct_torus:array<vec2<u32>>;

const VOXEL_MIP_WIDTH=4u;
// One thread per voxel cell writes structural opacity for all six faces,
// clearing empty texels and skipping unused emission loads.
@compute @workgroup_size(VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH)
fn publish(@builtin(global_invocation_id) p:vec3<u32>){
 let c=p.y/grid.n;
 let idx=voxel_index(grid,c,vec3(p.x,p.y%grid.n,p.z));
 for(var f=0u;f<VOXEL_FACES;f++){
  let a=f32(surfaces[idx].albedo_opacity[f]>>24u)*(1./255.);
  textureStore(output_mip,vec3(p.x+f*grid.n,p.y,p.z),vec4(0.,0.,0.,a));
 }
}
// Publish toroidal direct-lit radiance into logical 3D texture coordinates.
// Empty faces write zero directly, superseding a separate clear pass.
@compute @workgroup_size(VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH)
fn publish_direct(@builtin(global_invocation_id) p:vec3<u32>){
 let c=p.y/grid.n;
 let idx=voxel_index(grid,c,vec3(p.x,p.y%grid.n,p.z));
 let base=idx*VOXEL_FACES;
 for(var f=0u;f<VOXEL_FACES;f++){
  let dst=vec3(p.x+f*grid.n,p.y,p.z);
  if (surfaces[idx].albedo_opacity[f]>>24u)==0u {
   textureStore(output_mip,dst,vec4(0.));
   continue;
  }
  let packed=direct_torus[base+f];
  textureStore(output_mip,dst,vec4(unpack2x16float(packed.x),unpack2x16float(packed.y)));
 }
}
@compute @workgroup_size(VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH)
fn reduce(@builtin(global_invocation_id) p:vec3<u32>){
 if any(p>=textureDimensions(output_mip)){return;}
 let f=p.x/textureDimensions(output_mip).z;
 let axis=f/2u;
 // The positive face looks toward decreasing coordinates.
 var sum=vec4(0.);
 const LANES=4u;
 for(var lane=0u;lane<LANES;lane++){
  var q=2u*p;
  q[(axis+1u)%3u]+=lane%2u;
  q[(axis+2u)%3u]+=lane/2u;
  var r=q;
  q[axis]+=1u-f%2u;
  r[axis]+=f%2u;
  sum+=voxel_over(textureLoad(input_mip,q,0),textureLoad(input_mip,r,0));
 }
 textureStore(output_mip,p,sum*.25);
}

// The next mip stores eight exact occupancy bits for its eight mip-3
// macro-cells. Union all signs here so each ray needs just one load.
// Even the smallest base alpha (1/255) survives three /4 reductions.
@compute @workgroup_size(VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH,VOXEL_MIP_WIDTH)
fn macro_mask(@builtin(global_invocation_id) p:vec3<u32>){
 let dims=textureDimensions(output_mip);
 if any(p>=vec3(dims.z,dims.y,dims.z)) {return;}
 var bits=0u;
 const CHILDREN=8u;
 for(var i=0u;i<CHILDREN;i++){
  let child=p*2u+(vec3(i,i>>1u,i>>2u)&vec3(1u));
  for(var f=0u;f<VOXEL_FACES;f++){
   if textureLoad(input_mip,child+vec3(2u*dims.z*f,0u,0u),0).a>0.{
    bits|=1u<<i;
    break;
   }
  }
 }
 textureStore(output_mip,p,vec4(0.,0.,0.,f32(bits)));
}

// The surface torus can scroll relative to every logical atlas texel.
// Rebuild logical indices after structural changes.
struct ActiveFaces { cells:atomic<u32>, pad:u32, faces:array<u32> }
struct RelightBrick { base:vec3<u32>, cascade:u32 }
@group(0) @binding(4) var<storage,read_write> active_faces:ActiveFaces;
@group(0) @binding(5) var<storage,read_write> args:array<atomic<u32>,3>;
@group(0) @binding(6) var<storage,read> counts:array<u32>;
@group(0) @binding(8) var<storage,read> relight_bricks:array<RelightBrick>;
var<workgroup> first_group:u32;
// Each occupied brick emits at most 3072 / 64 = 48 descriptors.
// At most 48^3 * 4 * 6 / 64 = 41472 groups on either backend.
@compute @workgroup_size(GI_FACE_GROUP)
fn compact(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let p=id*VOXEL_BRICK;
 let key=brick_index(grid,p.y/grid.n,p%vec3(grid.n));
 let total=counts[key];
 let count=total&4095u;
 let groups=(count+GI_FACE_GROUP-1u)/GI_FACE_GROUP;
 if lane==0u && groups!=0u {
  atomicAdd(&active_faces.cells,total>>12u);
  first_group=atomicAdd(&args[0],groups);
  if first_group==0u {
   atomicStore(&args[1],1u);
   atomicStore(&args[2],1u);
  }
 }
 workgroupBarrier();
 if lane>=groups {return;}
 let index=2u*(first_group+lane);
 let offset=lane*GI_FACE_GROUP;
 let length=min(GI_FACE_GROUP,count-offset);
 active_faces.faces[index]=pack_face(p);
 active_faces.faces[index+1u]=(face_start(grid,key)+offset)|(length<<24u);
}
// Compact only bricks scheduled for incremental direct relighting.
@compute @workgroup_size(GI_FACE_GROUP)
fn compact_relight(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let brick=relight_bricks[id.x];
 let p=vec3(brick.base.x,brick.base.y+brick.cascade*grid.n,brick.base.z);
 let key=brick_index(grid,brick.cascade,brick.base);
 let total=counts[key];
 let count=total&4095u;
 let groups=(count+GI_FACE_GROUP-1u)/GI_FACE_GROUP;
 if lane==0u && groups!=0u {
  first_group=atomicAdd(&args[0],groups);
  if first_group==0u {
   atomicStore(&args[1],1u);
   atomicStore(&args[2],1u);
  }
 }
 workgroupBarrier();
 if lane>=groups {return;}
 let index=2u*(first_group+lane);
 let offset=lane*GI_FACE_GROUP;
 let length=min(GI_FACE_GROUP,count-offset);
 active_faces.faces[index]=pack_face(p);
 active_faces.faces[index+1u]=(face_start(grid,key)+offset)|(length<<24u);
}
