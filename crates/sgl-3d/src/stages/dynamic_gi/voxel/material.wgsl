// Both lighting passes evaluate the same decal-modified diffuse reflectance.
// Keep the structural surface intact so decals never invalidate geometry.
struct VoxelMaterial {
 geometry:vec3<f32>,
 normal:vec3<f32>,
 rho:vec3<f32>,
 dx:vec3<f32>,
 dy:vec3<f32>,
 list:ClusterRange,
}
fn voxel_material(p:vec3<f32>,f:u32,cell:f32,albedo:vec3<f32>,lit:bool)->VoxelMaterial {
 let axis=f/2u;
 var n=vec3(0.);
 n[axis]=select(1.,-1.,f%2u!=0u);
 var dx=vec3(0.);
 dx[(axis+1u)%3u]=cell;
 let dy=cross(n,dx);
 let list=cluster_volume_range(p);
 if !lit { return VoxelMaterial(n,n,vec3(0.),dx,dy,list); }
 let m=decal_surface(DecalSurface(albedo,n,1.,0.),list,p,n,dx,dy);
 return VoxelMaterial(n,m.normal,saturate(m.base*(1.-m.metallic)),dx,dy,list);
}

struct ActiveFaces { cells:u32, pad:u32, faces:array<u32> }
@group(1) @binding(4) var<storage,read> active_faces:ActiveFaces;
// Descriptors point at brick-local lists. The final group of a brick
// can be short. A sentinel rejects its inactive lanes before any loads
// from the field. Packed components cannot carry (max x=287, y=191).
fn face_position(i:u32)->vec3<u32>{
 let group=2u*(i/GI_FACE_GROUP);
 let lane=i%GI_FACE_GROUP;
 let span=active_faces.faces[group+1u];
 if lane>=span>>24u { return vec3(0xffffffffu); }
 let word=active_faces.faces[group]+active_faces.faces[(span&0xffffffu)+lane];
 return vec3(word&1023u,(word>>10u)&255u,word>>18u);
}
