// Group 1 of scene geometry: every instance's object record, at its index in
// the scene's object buffer. The scene's ray buffers (scene_rays.wgsl) are
// bindings 1 and 2 of the same group. Rust layout: shading::bind::scene.
@group(1) @binding(0) var<storage,read> objects:array<Object>;
// Group 1's instance shader data (Scene::set_instance_shader_data), beside
// the object records and not in them, so that a program without a game's
// shader reads records of the size it always did: each instance's this
// frame at twice its record's index and the last submitted frame's after
// it. Visible to the vertex stage alone, which passes a fragment its
// instance's (fragment_instance), so the fragment stage's storage buffers
// stay at S3D-1's floor. Rust layout: shading::bind::scene.
@group(1) @binding(3) var<storage,read> object_shader_data:array<vec4<f32>>;

fn raster_data(object:u32,previous:bool)->vec4<f32>{
 return object_shader_data[2u*object+select(0u,1u,previous)];
}
fn raster_object(index:u32)->Object{return objects[index];}
fn raster_identity(id:vec2<u32>)->vec2<u32>{return id;}
fn raster_placed(index:u32,p:vec3<f32>,previous:bool)->vec3<f32>{return p;}
