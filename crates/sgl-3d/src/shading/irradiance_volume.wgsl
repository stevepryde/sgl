// The irradiance volume's light at a receiver, which the one determination
// of indirect diffuse light takes (surface.wgsl). Reads `frame`,
// `irradiance_volume` and `baked_sampler`. The texture's layout is
// scene::irradiance_volume's: Bevy's (Rx, 2Ry, 3Rz), the X, Y and Z faces
// in turn along z and each slab's negative face at Ry + y.
//
// Ports Bevy 9d120361303727a66b62f31f0d053793af62417a's
// irradiance_volume_light (crates/bevy_pbr/src/light_probe/
// irradiance_volume.wesl 51-73: the position clamped to the edge cells'
// centres, three hardware trilinear taps of the faces the normal points
// to, blended by its squared components as Valve's ambient cube), MIT OR
// Apache-2.0 (src/LICENSE-bevy.txt). Changed: one volume, an axis-aligned
// lattice in the render frame, in place of Bevy's transformed cubes iterated
// per fragment; before the clamp, the position moves half a cell along the
// geometry normal, so a voxel face reads the cell before it, never the
// solid one behind it (Godot ed1daf0's SDFGI normal_bias is the precedent,
// servers/rendering/renderer_rd/shaders/environment/gi.glsl 195); a texel's
// alpha is the sky's occlusion toward its face, blended as its rgb is; the
// volume's share fades over the one cell past its extent (volume_share.wgsl)
// in place of Bevy's falloff; the sampler is `baked_sampler`, which the
// clamp keeps within each face's slab.
//
// The volume's light at a receiver (VolumeLight): its own light rgb(n),
// irradiance / PI; the share of the frame's ambient that reaches it, a(n),
// its sky visibility; and the volume's share.
fn irradiance_volume_light(position:vec3<f32>,geometry_normal:vec3<f32>,N:vec3<f32>)->VolumeLight {
 var light=VolumeLight(vec3(0.),1.,0.);
 if !baked_lighting_enabled || (frame.flags&FRAME_IRRADIANCE_VOLUME)==0u {
  return light;
 }
 let resolution=vec3<f32>(frame.irradiance_volume_cells);
 // The position in cells from the volume's least corner, half a cell along
 // the geometry normal when nonzero (DDGI probe ray misses pass vec3(0.)).
 var cells=(position-frame.irradiance_volume_origin)/frame.irradiance_volume_cell_size;
 if dot(geometry_normal,geometry_normal)>0. {
  cells+=normalize(geometry_normal)*.5;
 }
 light.share=volume_share(cells,resolution);
 if light.share<=0. {
  return light;
 }
 let atlas_resolution=resolution*vec3(1.,2.,3.);
 // Make sure to clamp to the edges to avoid texture bleed.
 let stp=clamp(cells,vec3(.5),resolution-vec3(.5));
 var filtered_stp=stp;
 if frame.irradiance_volume_step>0. {
  let s=min(frame.irradiance_volume_step,1.);
  let u=stp-vec3(.5);
  let f=fract(u);
  let w=.5*(1.-s);
  var edged=step(vec3(.5),f);
  if w>1e-4 {
   edged=smoothstep(vec3(.5-w),vec3(.5+w),f);
  }
  filtered_stp=floor(u)+mix(f,edged,min(s*4.,1.))+vec3(.5);
 }
 let uvw=filtered_stp/atlas_resolution;
 // The bottom half of each cube slice is the negative part, so choose it if
 // applicable on each slice.
 let neg_offset=select(vec3(0.),vec3(.5),N<vec3(0.));
 let uvw_x=uvw+vec3(0.,neg_offset.x,0.);
 let uvw_y=uvw+vec3(0.,neg_offset.y,1./3.);
 let uvw_z=uvw+vec3(0.,neg_offset.z,2./3.);
 let rgba_x=textureSampleLevel(irradiance_volume,baked_sampler,uvw_x,0.);
 let rgba_y=textureSampleLevel(irradiance_volume,baked_sampler,uvw_y,0.);
 let rgba_z=textureSampleLevel(irradiance_volume,baked_sampler,uvw_z,0.);
 // Use Valve's formula to sample.
 let blended=ambient_cube_blend(rgba_x,rgba_y,rgba_z,N);
 light.light=blended.rgb;
 light.sky_visibility=1.-blended.a;
 return light;
}
// Sky-visibility horizon below which a Baseline irradiance volume smoothly
// blocks directional sunlight (D-188).
const IRRADIANCE_VOLUME_SUN_SKY_HORIZON:f32=.15;
fn irradiance_volume_sun_visibility(position:vec3<f32>,geometry_normal:vec3<f32>,toward_light:vec3<f32>)->f32 {
 if (frame.flags&FRAME_IRRADIANCE_VOLUME_BASELINE)==0u {
  return 1.;
 }
 let field=irradiance_volume_light(position,geometry_normal,toward_light);
 if field.share<=0. {
  return 1.;
 }
 return mix(1.,smoothstep(0.,IRRADIANCE_VOLUME_SUN_SKY_HORIZON,field.sky_visibility),field.share);
}
