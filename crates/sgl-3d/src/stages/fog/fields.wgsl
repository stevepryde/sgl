// Godot 4.7.2-stable ed1daf0bf001b61586d9930840f2f1394092c079,
// servers/rendering/renderer_rd/shaders/environment/volumetric_fog.glsl
// (local UVW), volumetric_fog_process.glsl (MODE_DENSITY source) and
// scene/resources/3d/fog_material.cpp (density modulation), MIT,
// src/LICENSE-godot.txt. D-232: one linear RGBA sample, independent
// emission per metre, no fixed-point atomics or temporal lag. Integrate
// the part of each step inside the box, including sub-slice volumes.
const FOG_FIELDS:u32=5u;
struct LocalField {
 volume:FogVolumeRecord,
 first:vec3<u32>,
 count:u32,
 last:vec3<u32>,
 emission:vec3<f32>,
}
@group(2) @binding(0) var<uniform> fields:array<LocalField,FOG_FIELDS>;
@group(2) @binding(1) var field0:texture_3d<f32>;
@group(2) @binding(2) var field1:texture_3d<f32>;
@group(2) @binding(3) var field2:texture_3d<f32>;
@group(2) @binding(4) var field3:texture_3d<f32>;
@group(2) @binding(5) var field4:texture_3d<f32>;

// Ordinary bindings work on WebGPU without texture binding arrays.
fn field_sample(i:u32,uvw:vec3<f32>)->vec4<f32> {
 switch i {
  case 0u: { return textureSampleLevel(field0,history_sampler,uvw,0.); }
  case 1u: { return textureSampleLevel(field1,history_sampler,uvw,0.); }
  case 2u: { return textureSampleLevel(field2,history_sampler,uvw,0.); }
  case 3u: { return textureSampleLevel(field3,history_sampler,uvw,0.); }
  default: { return textureSampleLevel(field4,history_sampler,uvw,0.); }
 }
}

// Group 1 is the ordinary injection group with parity reversed. Read
// this frame's ordinary result and bounds, write the consumed predecessor.
// No field sample or lighting outside its box or beyond visible depth.
@compute @workgroup_size(4,4,4) fn inject_fields(@builtin(global_invocation_id) id:vec3<u32>) {
 if any(id>=froxels.size) {
  return;
 }
 let base=textureLoad(previous_scattering,id,0);
 if id.z>=(textureLoad(previous_bounds,id.xy,0).r>>16u) {
  textureStore(scattering,id,base);
  return;
 }
 // Most of a sparse plume's grid needs only the ordinary copy. Find
 // candidates before reconstructing the ray or loading any matrices.
 var mask=0u;
 let count=min(fields[0].count,FOG_FIELDS);
 for(var i=0u;i<count;i++) {
  if all(id>=fields[i].first) && all(id<=fields[i].last) {
   mask|=1u<<i;
  }
 }
 if mask==0u {
  textureStore(scattering,id,base);
  return;
 }
 let size=vec3<f32>(froxels.size);
 let offset=fog_sample_offset(false);
 let unit=(vec3<f32>(id)+vec3(offset.xy,.5))/size;
 let ray=(froxels.world_from_view*vec4(froxel_view_position(fog_froxel_ndc(unit.xy),1.),0.)).xyz;
 let eye=froxels.world_from_view[3].xyz;
 let z0=fog_slice_depth(max(0.,unit.z-1./size.z),froxels.length);
 // Bound 12 is the consumed history map, now the nearest opaque
 // endpoint of all readers. Integrate multiplies by the distance between
 // slice centres, so dividing by that same step conserves energy across
 // mixed wall/sky columns while the final slice still reaches Fog::length.
 let endpoint=bitcast<f32>(textureLoad(froxel_bounds,id.xy,0).r);
 let integrate_end=fog_slice_depth(unit.z,froxels.length);
 let step_end=select(integrate_end,froxels.length,id.z+1u==froxels.size.z);
 let z1=min(endpoint,step_end);
 let visible_step=integrate_end-z0;
 var start=z0;
 if fog_has_plane(froxels.medium_plane) {
  start=max(start,fog_medium_begins(eye,normalize(ray),froxels.medium_plane)/length(ray));
 }
 var density=0.;
 var scatter=vec3(0.);
 var emission=vec3(0.);
 // The two successive walks make at most 2 * FOG_FIELDS iterations
 // (all five bound textures twice). Exhaustion ignores excess bits.
 for(var n=0u;n<FOG_FIELDS;n++) {
  if mask==0u || start>=z1 {
   break;
  }
  let i=firstTrailingBit(mask);
  mask&=mask-1u;
  let box=fields[i].volume;
  let origin=(box.local_from_world*vec4(eye,1.)).xyz;
  let direction=(box.local_from_world*vec4(ray,0.)).xyz;
  let parallel=direction==vec3(0.);
  if any(parallel & (abs(origin)>box.half_size)) {
   continue;
  }
  let d=select(direction,vec3(1.),parallel);
  let a=(-box.half_size-origin)/d;
  let b=(box.half_size-origin)/d;
  let lo=select(min(a,b),vec3(start),parallel);
  let hi=select(max(a,b),vec3(z1),parallel);
  let enter=max(start,max(lo.x,max(lo.y,lo.z)));
  let leave=min(z1,min(hi.x,min(hi.y,hi.z)));
  if leave<=enter {
   continue;
  }
  let local=origin+direction*mix(enter,leave,offset.z);
  let uvw=local/(2.*box.half_size)+vec3(.5);
  var weight=(leave-enter)/visible_step;
  if box.edge_fade>0. {
   let face=box.half_size-abs(local);
   let side=min(box.half_size.x,min(box.half_size.y,box.half_size.z));
   weight*=pow(clamp(min(face.x,min(face.y,face.z))/side,0.,1.),box.edge_fade);
  }
  let sample=field_sample(i,uvw);
  if !all_finite(sample) {
   continue;
  }
  let medium=max(sample,vec4(0.))*weight;
  let added=medium.a*box.density;
  density+=added;
  scatter+=added*box.albedo;
  emission+=medium.rgb*fields[i].emission;
 }
 if any(scatter>vec3(0.)) {
  let n0=fog_froxel_ndc(vec2<f32>(id.xy)/size.xy)+froxels.projection.zw;
  let n1=fog_froxel_ndc(vec2<f32>(id.xy+vec2(1u))/size.xy)+froxels.projection.zw;
  let light=froxel_light(eye+ray*z1,normalize(ray),unit.xy*froxels.render_size,unit,n0,n1,z0,z1,fog_ambient()*froxels.ambient);
  emission+=light*scatter;
 }
 let combined=base+vec4(emission,density);
 textureStore(scattering,id,select(base,min(combined,vec4(65504.)),all_finite(combined)));
}
