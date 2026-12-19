// Ray helpers are unreachable in scatter raster entries. Only the compact
// provider uses binding 0 in these entries.
@group(1) @binding(0) var<storage,read> objects:array<Object>;
@group(1) @binding(0) var<storage,read> scatter:ScatterStorage;
struct ScatterEyes{eyes:array<vec4<f32>,2>,lo:vec3<f32>,first:u32,hi:vec3<f32>,mesh:u32,}
@group(1) @binding(3) var<storage,read> scatter_eyes:ScatterEyes;
fn raster_data(i:u32,previous:bool)->vec4<f32>{return scatter_record(i).shader_data;}
fn raster_object(i:u32)->Object{
 var o:Object;
 o.model=scatter_pose(i);
 o.previous_model=o.model;
 o.flags=OBJECT_STATIC|select(0u,OBJECT_MIRRORED,i>=scatter.split);
 o.override_tint=vec4(1.);
 return o;
}
fn raster_identity(id:vec2<u32>)->vec2<u32>{return vec2(0u);}
fn raster_placed(i:u32,p:vec3<f32>,previous:bool)->vec3<f32>{
 return p*scatter_scale(scatter_pose(i)[3].xyz,scatter_eyes.eyes[select(0u,1u,previous)].xyz);
}
