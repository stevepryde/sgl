// One Jacobi step. D is immutable, including its directional mips.
// No sky term here: it entered D in the direct pass.
@group(1) @binding(1) var<storage,read> surfaces:array<VoxelSurface>;
@group(1) @binding(2) var output_mip:texture_storage_3d<rgba16float,write>;
@group(1) @binding(3) var direct_light:texture_3d<f32>;
@compute @workgroup_size(GI_FACE_GROUP)
fn propagate(@builtin(global_invocation_id) lane:vec3<u32>){
 let id=face_position(lane.x);
 if id.x==0xffffffffu { return; }
 let value=textureLoad(direct_light,id,0);

 let g=frame.dynamic_gi;
 let c=id.y/g.n;
 let f=id.x/g.n;
 let q=id%vec3(g.n);
 let grid=g.cascades[c];
 let p=grid.origin+(vec3<f32>(q)+.5)*grid.cell;
 let s=surfaces[voxel_index(g,c,q)];
 let albedo=unpack4x8unorm(s.albedo_opacity[f]).rgb;
 let lit=(s.caster[1u]&(1u<<(16u+f)))!=0u;
 let m=voxel_material(p,f,grid.cell,albedo,lit);
 if !any(m.rho>vec3(0.)) {
  textureStore(output_mip,id,value);
  return;
 }
 let reflected=voxel_diffuse(direct_light,linear_sampler,g,p,m.normal,m.geometry);
 textureStore(output_mip,id,vec4(min(vec3(65504.),value.rgb+value.a*m.rho*reflected.rgb),value.a));
}
