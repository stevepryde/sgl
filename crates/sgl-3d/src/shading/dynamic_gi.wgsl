// Wicked Engine 4323a33 (MIT), WickedEngine/shaders/vxgi_temporalCS.hlsl:
// opposing signed axes in +X, -X, +Y, -Y, +Z, -Z order.
const VOXEL_BRICK=8u;
const VOXEL_FACES=6u;
const VOXEL_CASCADES=4u;
struct VoxelCascadeUniform {
 origin:vec3<f32>, cell:f32,
 wrap:vec3<u32>, pad:u32,
}
struct VoxelGiUniform {
 eye:vec3<f32>, n:u32,
 count:u32, cones:u32, steps:u32, pad:u32,
 cascades:array<VoxelCascadeUniform,VOXEL_CASCADES>,
}
struct VoxelSurface {
 albedo_opacity:array<u32,VOXEL_FACES>,
 emission:array<u32,VOXEL_FACES>,
 caster:array<u32,2>,
}
fn voxel_index(g:VoxelGiUniform,c:u32,p:vec3<u32>)->u32 {
 let q=(p+g.cascades[c].wrap)%vec3(g.n);
 return q.x+g.n*(q.y+g.n*(q.z+g.n*c));
}
// The torus retains up to six faces per cell. Each brick can occupy
// 48 groups of 64. The front of the list reserves two words per group
// for its logical base and physical range, rebuilt on each scroll.
const GI_FACE_GROUP=64u;
const GI_BRICK_FACES=VOXEL_BRICK*VOXEL_BRICK*VOXEL_BRICK*VOXEL_FACES;
fn brick_index(g:VoxelGiUniform,c:u32,p:vec3<u32>)->u32 {
 let n=g.n/VOXEL_BRICK;
 let q=((p+g.cascades[c].wrap)%vec3(g.n))/VOXEL_BRICK;
 return q.x+n*(q.y+n*(q.z+n*c));
}
fn face_start(g:VoxelGiUniform,brick:u32)->u32{
 return 2u*g.n*g.n*g.n*g.count*VOXEL_FACES/GI_FACE_GROUP+brick*GI_BRICK_FACES;
}
fn pack_face(p:vec3<u32>)->u32 { return p.x|(p.y<<10u)|(p.z<<18u); }
// RGB9E5, shared exponent biased by 15 and nine fractional bits.
fn voxel_pack_hdr(rgb:vec3<f32>)->u32 {
 let v=clamp(rgb,vec3(0.),vec3(65408.));
 let peak=max(v.x,max(v.y,v.z));
 var e=clamp(floor(log2(max(peak,exp2(-16.))))+16.,0.,31.);
 if round(peak*exp2(24.-e))>=512. { e=min(e+1.,31.); }
 let m=vec3<u32>(round(v*exp2(24.-e)));
 return m.x|(m.y<<9u)|(m.z<<18u)|(u32(e)<<27u);
}
fn voxel_hdr(bits:u32)->vec3<f32> {
 return vec3<f32>(vec3(bits,bits>>9u,bits>>18u)&vec3(511u))*exp2(f32(bits>>27u)-24.);
}
fn voxel_over(front:vec4<f32>,back:vec4<f32>)->vec4<f32> {
 return front+(1.-front.a)*back;
}
