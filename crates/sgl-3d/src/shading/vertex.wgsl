// Scene geometry's vertex stage: the drawn instance's transform of
// positions, normals and tangents by its object record
// (material_shader.wgsl places the vertex). Reads `view` and `objects`. The
// fragment a vertex interpolates (`Fragment`) is declared by the program's
// shader inputs, shader_inputs_none.wgsl or shader_inputs_bound.wgsl, since
// only a program that composes a game's shader carries what its functions
// pass (D-180).
// Keep projection separate from the view transform. Precomposing P*V lets
// translation cancellation corrupt tiny depth gaps before rasterization.
// Upchurch & Desbrun, Tightening the Precision of Perspective Rendering (2012).
fn scene_clip_position(world:vec4<f32>,view:mat4x4<f32>,projection:mat4x4<f32>)->vec4<f32> {
 let view_position=view*world;
 return projection*view_position;
}
// Whether the pose of the instance whose object record is at index `object`
// mirrors: its record's OBJECT_MIRRORED, which the CPU sets where the
// pose's determinant is negative, as it chooses the instance's pipeline
// variant's cull, so no stage takes the determinant itself.
fn object_mirrored(object:u32)->bool {
 return (raster_object(object).flags&OBJECT_MIRRORED)!=0u;
}
// Cofactor(model) is inverse-transpose(model) times its determinant. Only
// normal direction survives interpolation; remove the determinant sign here
// (`mirrored`, object_mirrored).
fn object_normal(model:mat4x4<f32>,normal:vec3<f32>,mirrored:bool)->vec3<f32> {
 return cofactor_normal(model,normal)*select(1.,-1.,mirrored);
}
// The tangent `t` under `model`, in the plane of `normal`, the unit world
// normal object_normal gave its vertex, so a vertex takes the cofactor once.
fn object_tangent(model:mat4x4<f32>,t:vec4<f32>,normal:vec3<f32>,mirrored:bool)->vec4<f32> {
 let n=normal;
 let transformed=(model*vec4(t.xyz,0.)).xyz;
 let projected=transformed-n*dot(n,transformed);
 let handed=t.w*select(1.,-1.,mirrored);
 if dot(projected,projected)==0. {
  return vec4(0.,0.,0.,handed);
 }
 return vec4(normalize(projected),handed);
}
// The rotation-independent scale of `model` on each axis, which takes a
// volume's thickness, given in the mesh's units (KHR_materials_volume), into
// the world's: the one owner of that scale, which every volume lobe takes,
// the refracted one along its ray (transmission.wgsl) and the diffusely
// transmitted one as one length (transmission_world_thickness).
fn transmission_model_scale(model:mat4x4<f32>)->vec3<f32> {
 return vec3(length(model[0].xyz),length(model[1].xyz),length(model[2].xyz));
}
// A volume's thickness `thickness`, in the mesh's units, as one world length
// for an instance posed by `model`: times the mean of its axis scales
// (transmission_model_scale), as the Khronos glTF Sample Renderer 0686eb2
// scales it for diffuse transmission (source/Renderer/shaders/pbr.frag
// 174–177).
fn transmission_world_thickness(thickness:f32,model:mat4x4<f32>)->f32 {
 let scale=transmission_model_scale(model);
 return thickness*(scale.x+scale.y+scale.z)/3.;
}
// Raster winding reverses under mirrored poses; material sides stay
// authored: whether a face raster takes as `front` of the instance whose
// object record is at index `object` is its material's front.
fn object_front(object:u32,front:bool)->bool {
 return front!=object_mirrored(object);
}
// The interpolated vertex normal `normal`, unit, on the side shaded: the
// material's `front`, or its back.
fn side_normal(normal:vec3<f32>,front:bool)->vec3<f32> {
 return normalize(normal)*select(-1.0,1.0,front);
}
// The world-space point of `position` on the instance whose object record is
// at index `object`. Both `vertex` and `depth_vs` place their `@invariant`
// raster clip position through this and `scene_raster_clip`.
fn object_world_point(object:u32,position:vec3<f32>)->vec4<f32> {
 return raster_object(object).model*vec4(raster_placed(object,position,false),1.);
}
// Where raster draws the world point `world`: its clip position, which
// the view's jitter offsets in xy by 2 * jitter * w. The transmitted light's
// exit point projects through it too (transmission.wgsl).
fn scene_raster_clip(world:vec4<f32>)->vec4<f32> {
 let clip=scene_clip_position(world,view.view,view.projection);
 return vec4(clip.xy+2.*view.jitter*clip.w,clip.zw);
}
