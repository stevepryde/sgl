// The material's shader functions (shader_contract.wgsl) where SGL3D calls
// them. Its vertex function: in every pass that rasterises scene geometry,
// after SGL3D's
// deformation and before the instance's pose, as Filament ef1a133 calls
// materialVertex() after morphing and skinning (shaders/src/surface_main.vs)
// and Godot b130438 its vertex() over its already skinned vertices
// (scene_forward_clustered.glsl). The camera's passes that write motion
// evaluate it again at the last submitted frame (motion_vertices), with that
// frame's time, phase, parameters, pose and instance data, as Godot's
// motion-vector variant calls vertex_shader() twice
// (scene_forward_clustered.glsl 776–860). Its surface function: where
// surface_raster.wgsl's raster_material and a masked caster's coverage
// evaluate the material, at the context material_context gives it. Reads
// `view`, `frame`, `objects` and its program's inputs (material_instance,
// material_shader_params).

// Whether the pipeline writes motion, so its vertices are evaluated at the
// last submitted frame too: a pipeline constant (view::pipelines), off for
// the blended draws and the temporal composition mask, which write none. It
// changes no input of the evaluation this frame.
override motion_vertices:bool=true;
// What material_vertex evaluates the instance whose object record is at
// index `object` at: this frame, or the last submitted one (`previous`).
fn material_vertex_context(object:u32,previous:bool)->VertexContext {
 if previous {
  return VertexContext(raster_object(object).previous_model,material_instance(object,true),frame.previous_elapsed_seconds,frame.previous_animation_phase,true);
 }
 return VertexContext(raster_object(object).model,material_instance(object,false),frame.elapsed_seconds,frame.animation_phase,false);
}
// `rest` as the material's vertex function places it for the instance at
// `object`, this frame or the last submitted one (`previous`): a normal the
// function changed is made unit again, and one it made zero, which has no
// direction and which the contract does not allow, keeps the rest normal
// rather than becoming NaN; the pose's transforms (object_normal,
// object_tangent) make the tangent perpendicular to it.
fn material_shaded_vertex(object:u32,rest:MaterialVertex,previous:bool)->MaterialVertex {
 var shaded=material_vertex(rest,material_vertex_context(object,previous),material_shader_params(previous));
 if any(shaded.normal!=rest.normal) {
  let length2=dot(shaded.normal,shaded.normal);
  shaded.normal=select(rest.normal,shaded.normal*inverseSqrt(length2),length2>0.);
 }
 return shaded;
}
// The fragment of vertex `rest` of the instance whose object record is at
// index `object`, with its second UV set. Motion is
// measured from `previous_position` at the instance's previous pose, where
// the pipeline writes motion as the material's vertex function places it
// at the last submitted frame, with this frame's normal and tangent.
fn vertex(object:u32,rest:MaterialVertex,uv1:vec2<f32>,previous_position:vec3<f32>)->Fragment {
 var o:Fragment;
 let model=raster_object(object).model;
 let v=material_shaded_vertex(object,rest,false);
 let p=object_world_point(object,v.position);
 o.clip=scene_raster_clip(p);
 o.world=p.xyz;
 let mirrored=object_mirrored(object);
 o.normal=object_normal(model,v.normal,mirrored);
 o.tangent=object_tangent(model,v.tangent,normalize(o.normal),mirrored);
 o.uv=v.uv;
 o.uv1=uv1;
 o.color=v.color;
 fragment_set_shader_inputs(&o,v.custom,material_instance(object,false));
 let current=view.stable_view_projection*p;
 o.current_clip=current.xyw;
 var previous=rest;
 previous.position=previous_position;
 if motion_vertices {
  previous=material_shaded_vertex(object,previous,true);
 }
 o.previous_clip=(view.previous_view_projection*(raster_object(object).previous_model*vec4(raster_placed(object,previous.position,true),1))).xyw;
 return o;
}
// The unit view vector of the pass's view at `world` (pbr_view): toward its
// eye under a perspective projection, its backward axis, its view matrix's
// third row, under an orthographic one.
fn material_view(world:vec3<f32>)->vec3<f32> {
 let backward=vec3(view.view[0].z,view.view[1].z,view.view[2].z);
 return pbr_view(world,view.eye,backward,projection_perspective(view.projection));
}
// A fragment's position's screen derivatives under the view's mip bias, as
// material samples follow their UVs': the footprint along which decals and
// spot cookies select the decal atlas's level.
fn raster_position_dx(world:vec3<f32>)->vec3<f32> {
 return dpdx(world)*exp2(view.mip_bias);
}
fn raster_position_dy(world:vec3<f32>)->vec3<f32> {
 return dpdy(world)*exp2(view.mip_bias);
}
// What the material's surface function evaluates a fragment of the instance
// whose object record is at index `object` at (shader_contract.wgsl's
// SurfaceContext): its render-frame position `world`, geometry normal on
// the shaded side, UV, colour and `custom`, its instance's shader data
// `instance`, which its vertex passed it (material_instance), whether it is
// the material's authored front, and its `pixel` in the pass's target. A
// shadow view's eye and depth are its light's view's.
fn material_context(object:u32,world:vec3<f32>,geometry_normal:vec3<f32>,uv:vec2<f32>,color:vec4<f32>,custom:vec4<f32>,instance:vec4<f32>,front:bool,pixel:vec2<f32>)->SurfaceContext {
 let model=raster_object(object).model;
 let view_depth=-(view.view*vec4(world,1.)).z;
 let dx=raster_position_dx(world);
 let dy=raster_position_dy(world);
 return SurfaceContext(world,geometry_normal,material_view(world),uv,color,custom,instance,model,transmission_model_scale(model),frame.elapsed_seconds,frame.animation_phase,front,pixel,view_depth,dx,dy,max(length(dx),length(dy)),frame.primary_sun.sun_dir,frame.primary_sun.sun_color);
}
