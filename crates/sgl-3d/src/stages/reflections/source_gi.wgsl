// Deferred GI shares its receiver calculation with inline shading.
// The half-rate pass and completion fallback use the same G-buffer inputs.
@group(1) @binding(0) var<uniform> frame:Frame;
@group(1) @binding(1) var dynamic_gi_atlas:texture_3d<f32>;
@group(1) @binding(4) var light_grid:texture_3d<f32>;
@group(1) @binding(2) var linear_sampler:sampler;
// The light, 0 at every other pixel, for DiagnosticTarget::DynamicGiLight
// while source_gi_light_enabled; a stand-in otherwise.
@group(1) @binding(3) var source_gi_light:texture_storage_2d<rgba32float,write>;
override source_gi_light_enabled:bool=false;

fn source_needs_sky()->bool {
 return gi_sky_active() || source_gi_light_enabled;
}
fn source_sky(base:vec3<f32>,geometry:vec3<f32>,v:vec3<f32>,m:GBufferMaterial,aniso:vec4<f32>)->vec4<f32> {
 return specular_dominant_sky_direction(base,geometry,geometry,v,m.roughness,m.coat,m.coat_roughness,aniso);
}
@group(1) @binding(5) var half_light:texture_2d<f32>;
@group(1) @binding(6) var half_sky:texture_2d<f32>;
struct HalfGi {
 @location(0) bounce:vec4<f32>,
 @location(1) sky:vec4<f32>,
}
// Negative alpha means no representative. Integer pairs encode its
// offset in the 2x2 block, leaving [0,1] for sky visibility.
const GI_BLOCK=4u;
@fragment fn resolve_gi(@builtin(position) position:vec4<f32>)->HalfGi {
 let size=textureDimensions(source_scene);
 let origin=2u*vec2<u32>(position.xy);
 let need_sky=source_needs_sky();
 for(var i=0u;i<GI_BLOCK;i++){
  let id=origin+vec2(i&1u,i>>1u);
  if any(id>=size) { continue; }
  let p=vec2<i32>(id);
  if !gbuffer_deferred(textureLoad(source_scene,p,0).a) { continue; }
  let z=textureLoad(source_depth,p,0);
  if z<=0. || !gbuffer_lit(textureLoad(source_f0,p,0)) { continue; }
  let world=source_world(z,id,size,source_camera);
  let normals=textureLoad(source_normal,p,0);
  let base=gbuffer_base_normal(normals);
  let geometry=gbuffer_coat_normal(normals);
  var sky=vec4(0.,0.,1.,1.);
  if need_sky {
   let view=pbr_view(world,source_camera.eye.xyz,-source_camera.forward,(source_camera.flags&SOURCE_ORTHOGRAPHIC)==0u);
   let anisotropy=gbuffer_load_anisotropy(source_anisotropy,p);
   sky=source_sky(base,geometry,view,gbuffer_material(textureLoad(receiver_material,p,0)),gbuffer_anisotropy(anisotropy));
  }
  let t=gi_transport_sky(world,geometry,base,sky,need_sky);
  return HalfGi(min(vec4(65504.),t.bounce),vec4(octahedral_encode(sky.xyz),sky.w,t.visibility+2.*f32(i)));
 }
 return HalfGi(vec4(0.),vec4(0.,0.,0.,-1.));
}
fn source_transport(id:vec2<u32>,world:vec3<f32>,base:vec3<f32>,geometry:vec3<f32>,sky:vec4<f32>,need_sky:bool,camera:SourceCamera)->GiTransport {
 let dims=textureDimensions(half_light);
 if dims.x>1u {
  let home=id/2u;
  if all(home<dims) {
   let home_sky=textureLoad(half_sky,home,0);
   if home_sky.a>=0. {
    let home_code=u32(home_sky.a*.5);
    let home_q=2u*home+vec2(home_code&1u,home_code>>1u);
    if all(home_q==id) {
     return GiTransport(textureLoad(half_light,home,0),select(1.,saturate(home_sky.a-2.*f32(home_code)),need_sky));
    }
   }
  }
  let size=textureDimensions(source_scene);
  let inv_z=1./source_view_depth(world,camera);
  var visibility=0.;
  var compatible=0.;
  var sum=vec4(0.);
  var support=0.;
  let parity=id&vec2(1u);
  for(var i=0u;i<GI_BLOCK;i++){
   let dx=i&1u;
   let dy=i>>1u;
   if dx>parity.x || dy>parity.y { continue; }
   let tap=home+vec2(dx,dy);
   if any(tap>=dims) { continue; }
   let value=textureLoad(half_sky,tap,0);
   if value.a<0. { continue; }
   let code=u32(value.a*.5);
   let q=2u*tap+vec2(code&1u,code>>1u);
   let kernel=saturate(vec2(1.)-.5*abs(vec2<f32>(q)-vec2<f32>(id)));
   let spatial=kernel.x*kernel.y;
   if spatial==0. { continue; }
   let point=source_world(textureLoad(source_depth,q,0),q,size,camera);
   let normal=gbuffer_base_normal(textureLoad(source_normal,q,0));
   let weight=bilateral_weight(spatial,point-world,inv_z,base,normal);
   if weight<=0. { continue; }
   sum+=weight*textureLoad(half_light,tap,0);
   if need_sky {
    // Require the two directions to fit the narrower GGX slope
    // (tan(theta) = alpha), allowing for octahedral roundoff.
    let slope=min(value.z,sky.w);
    let alignment=min(.999,inverseSqrt(1.+slope*slope));
    if dot(octahedral_decode(value.xy),sky.xyz)>=alignment && abs(value.z-sky.w)<=.15 {
     visibility+=weight*(value.a-2.*f32(code));
     compatible+=weight;
    }
   }
   support+=weight;
  }
  if support>.01 {
   let bounce=sum/support;
   if !need_sky {
    return GiTransport(bounce,1.);
   }
   if compatible>.01 {
    return GiTransport(bounce,saturate(visibility/compatible));
   }
   if gi_coverage(world)==0. { return GiTransport(bounce,1.); }
   return GiTransport(bounce,voxel_sky(dynamic_gi_atlas,linear_sampler,frame.dynamic_gi,world,geometry,sky));
  }
 }
 return gi_transport_sky(world,geometry,base,sky,need_sky);
}
fn source_resolved_light(id:vec2<u32>,world:vec3<f32>,base:vec3<f32>,geometry_normal:vec3<f32>,v:vec3<f32>,material:GBufferMaterial,aniso:vec4<f32>,environment_scale:f32,camera:SourceCamera)->vec4<f32> {
 let need_sky=source_needs_sky();
 var sky=vec4(0.,0.,1.,1.);
 if need_sky {
  sky=source_sky(base,geometry_normal,v,material,aniso);
 }
 let t=source_transport(id,world,base,geometry_normal,sky,need_sky,camera);
 let field=grid_sample(world,geometry_normal);
 let gi=gi_receiver(world,base,environment_scale,1.-field.a,t);
 let indirect=grid_indirect(field,base,environment_scale,gi);
 let floor_light=frame_ambient_floor(world,camera.eye.xyz,base,indirect.a);
 return vec4(indirect.rgb+floor_light,indirect.a);
}
// Keeps pixel `p`'s deferred light `light` (0 where it has none) for
// diagnostics.
fn source_deferred_keep(p:vec2<i32>,light:vec4<f32>) {
 if source_gi_light_enabled {
  textureStore(source_gi_light,p,light);
 }
}
