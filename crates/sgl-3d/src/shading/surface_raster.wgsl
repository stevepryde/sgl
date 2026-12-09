// A fragment's position's screen derivatives under the view's mip bias, as
// material samples follow their UVs': the footprint along which decals and
// spot cookies select the decal atlas's level.
fn raster_position_dx(i:Fragment)->vec3<f32> {
 return dpdx(i.world)*exp2(view.mip_bias);
}
fn raster_position_dy(i:Fragment)->vec3<f32> {
 return dpdy(i.world)*exp2(view.mip_bias);
}
// The bounds of the lightmap chart a fragment's vertices name, read from the
// scene source only where its vertex stage found the irradiance atlas reads
// them (its chart's word not zero), else zero, which nothing then reads.
fn raster_lightmap_bounds(i:Fragment)->vec4<f32> {
 if i.lightmap_chart==0u {
  return vec4(0.);
 }
 return scene_v4(i.lightmap_chart);
}
// A rasterized fragment's Surface: its evaluated material, decals and
// per-lobe filtered roughness, shared by every camera and capture pass.
// Each lobe filters its perceptual roughness in uniform control flow from
// its own normal's screen derivatives (pbr_kernel_roughness) plus its own
// normal map's Toksvig variance (base already folded in raster_material,
// clearcoat added here), so a high-frequency base normal map does not
// roughen a smooth clearcoat. Sheen stays filtered by the geometry normal.
// Its decals are those of `clusters`, the cluster that holds it; its
// material `m` (raster_material).
fn raster_surface(i:Fragment,front:bool,m:MaterialSurface,clusters:ClusterRange)->Surface {
 let object=fragment_object(i);
 let geometry_normal=surface_geometry_normal(i,front);
 let unlit=(material.flags&MATERIAL_UNLIT)!=0u;
 let position_dx=raster_position_dx(i);
 let position_dy=raster_position_dy(i);
 let geometry_kernel=surface_kernel_roughness(i);
 var decaled=DecalSurface(m.base_color.rgb,m.normal,m.roughness,m.metallic);
 if !unlit {
  decaled=decal_surface(decaled,clusters,i.world,geometry_normal,position_dx,position_dy);
 }
 let n=decaled.normal;
 let base_kernel=pbr_kernel_roughness(n);
 var anisotropy=vec4(0.);
 if material.anisotropy_strength>0. {
  anisotropy=surface_anisotropy(i,front,n);
 }
 var s:Surface;
 s.position=i.world;
 s.view=material_view(i.world);
 s.normal=n;
 s.geometry_normal=geometry_normal;
 s.base=vec4(decaled.base,m.base_color.a);
 s.metallic=decaled.metallic;
 // The specular colour map's texel, from the program's occlusion and
 // specular provider, as raster_material takes the specular map's, whose
 // strength is the material surface's.
 let specular_color=material_specular_color_texel(i.uv,i.uv1);
 s.dielectric_f0=material_surface_f0(material,specular_color,m.ior,m.specular);
 s.specular=m.specular;
 s.roughness=pbr_filtered_roughness(decaled.roughness,base_kernel);
 // The coat's normal is the record's coat's, taken only where the record
 // has a coat: a uniform branch, since its frame and per-lobe normal
 // filtering take derivatives (surface_map_frame, pbr_kernel_roughness),
 // which WGSL allows only in uniform control flow.
 s.coat=m.clearcoat;
 s.coat_normal=geometry_normal;
 var coat_kernel=geometry_kernel;
 var coat_toksvig=0.;
 if material.coat>0. {
  let coat_sample=surface_coat_normal_sample(i,front);
  s.coat_normal=coat_sample.normal;
  coat_toksvig=coat_sample.variance;
  if normal_maps_enabled && (material.maps&MATERIAL_MAP_COAT_NORMAL)!=0u {
   coat_kernel=pbr_kernel_roughness(s.coat_normal);
   s.coat_normal_mapped=true;
  }
 }
 // A coatless surface's coat normal is its base normal (Surface). A coated
 // record keeps its coat normal where its texel's coat is 0, as the
 // G-buffer records it (stable_material).
 if material.coat<=0. && s.coat<=0. {
  s.coat_normal=n;
 }
 s.coat_roughness=pbr_filtered_roughness(m.coat_roughness,coat_kernel+coat_toksvig);
 // The sheen's and the diffuse transmission's maps are sampled only where
 // their factor leaves them anything to scale. The sheen's roughness is
 // filtered by the geometry normal's variance, as Filament ef1a133 filters
 // it (surface_shading_lit.fs 154–160).
 var sheen_roughness=material.sheen_roughness;
 if any(material.sheen>vec3(0.)) {
  s.sheen=material_sheen(material,material_sheen_color_texel(i.uv,i.uv1));
  sheen_roughness=material_sheen_roughness(material,material_sheen_roughness_texel(i.uv,i.uv1));
 }
 s.sheen_roughness=pbr_filtered_roughness(sheen_roughness,geometry_kernel);
 s.diffuse_transmission_color=material.diffuse_transmission_color;
 if material.diffuse_transmission>0. {
  s.diffuse_transmission=material_diffuse_transmission(material,material_diffuse_transmission_texel(i.uv,i.uv1));
  s.diffuse_transmission_color=material_diffuse_transmission_color(material,material_diffuse_transmission_color_texel(i.uv,i.uv1));
  // Its volume, which the transmitted lobe lies behind and crosses.
  s.volume_thickness=transmission_world_thickness(m.thickness,objects[object].model);
  s.volume_attenuation=m.attenuation;
 }
 s.anisotropy=anisotropy;
 s.emission=raster_emission(i,m.emission);
 s.environment_scale=material.environment_scale;
 s.occlusion=m.occlusion;
 s.unlit=unlit;
 s.front=front;
 s.moving=(objects[object].flags&OBJECT_STATIC)==0u;
 s.baked=(material_bindings.flags&MATERIAL_BINDING_BAKED)!=0u;
 s.uv=i.uv;
 s.lightmap_uv=i.lightmap_uv;
 s.lightmap_bounds=raster_lightmap_bounds(i);
 s.baked_irradiance=objects[object].baked_irradiance;
 if films_enabled && material.iridescence>0. {
  let strength=material_iridescence(material,material_iridescence_texel(i.uv,i.uv1));
  let thickness=material_iridescence_thickness(material,material_iridescence_thickness_texel(i.uv,i.uv1));
  s.film=surface_film(s,strength,material.iridescence_ior,thickness);
 }
 return s;
}
// The camera's pixel and the cluster that holds the fragment: opaque
// camera passes (`source_fs`, `fused_opaque_fs`) never draw a probe capture,
// so keeping these literals lets the shader compiler fold away probe-capture
// environment specular and non-camera shadow paths.
fn camera_raster_context(i:Fragment)->ShadeContext {
 return ShadeContext(i.clip.xy,SHADOW_RECEIVER_CAMERA,false,false,cluster_range(i.world,i.clip.xy),untraced_reflection(),raster_position_dx(i),raster_position_dy(i));
}
// The view's pixel and the cluster that holds a forward-drawn fragment (`fs`).
// A probe capture is not the frame's camera: it adds its own environment
// specular and occludes by its material's occlusion itself.
fn raster_context(i:Fragment)->ShadeContext {
 let capture=(view.flags&VIEW_PROBE_CAPTURE)!=0u;
 return ShadeContext(i.clip.xy,select(SHADOW_RECEIVER_CAMERA,SHADOW_RECEIVER_CAPTURE,capture),capture,capture,cluster_range(i.world,i.clip.xy),untraced_reflection(),raster_position_dx(i),raster_position_dy(i));
}
