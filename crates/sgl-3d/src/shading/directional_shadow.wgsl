// The shadowed directional light's cascades (Frame.shadow_cascades,
// view::cascades): which one a receiver takes, and its filtered visibility.
// Reads `view`, `frame`, `directional_shadow_map` and `shadow_sampler`.
//
// Ports Bevy 9d12036 crates/bevy_pbr/src/render/shadows.wesl
// (get_cascade_index, world_to_directional_light_local,
// sample_directional_cascade, fetch_directional_shadow), MIT OR Apache-2.0
// (src/LICENSE-bevy.txt). Changes: one light has cascades, the frame's; the
// biases are Bevy's DirectionalLight defaults rather than per-light values;
// and probe captures and ray hits, which have no camera depth, take the
// first cascade that holds them (directional_shadow_at).
//
// The camera's soft filter (sample_directional_soft) estimates the
// penumbra as Filament ef1a133's directional PCSS does
// (shaders/src/surface_shadowing.fs, physicalSearchRadius and
// penumbraWidth, Apache-2.0, src/LICENSE-filament.txt): the light's disc
// radius times the receiver's metres from the cascade's near plane to
// search, and times the metres between receiver and blocker for the
// penumbra. Godot b130438's sample_directional_soft_shadow takes the ratio
// (receiver - blocker) / (1 - blocker), measured from the cascade's near
// plane, so its penumbra changes with the cascade's fit and differs
// between cascades; a ray within the disc gives the metres form, so the
// maps match ray-traced shadows. Changes: no maxSearchRadius clamp.
// Filament bounds its search by its moment maps' mip chain and a 1 m
// default, which a search of loaded texels has no counterpart for. Each
// cascade therefore searches from its own near plane, so in a blend band
// the two cascades search different footprints and, among several
// casters, can find different blockers: the penumbra is the same in every
// cascade for a given set of blockers. Its taps follow the receiver's
// plane (shadow_sampling.wgsl's receiver plane depth bias, no steeper than
// receiver_plane_normal allows): a cascade is orthographic, so the plane
// has one slope across its map (directional_cascade_plane_slope), which an
// unoccluded 45 degree slope under a sun of 6 to 10 degrees holds at 1
// (0.997 to 0.84 at the receiver's one depth, #841).
//
// The camera's fog takes Godot b130438's lookup instead
// (directional_shadow_medium, from servers/rendering/renderer_rd/shaders/
// environment/volumetric_fog_process.glsl, MODE_DENSITY's directional
// lights, MIT, src/LICENSE-godot.txt): the one cascade at the point's view
// depth, no receiver offset, and the fog tap. Changes: beyond the last
// cascade the fog is unshadowed, as surfaces are, where Godot fades the
// last cascade out by the light's shadow fade.

// Bevy's DirectionalLight::DEFAULT_SHADOW_DEPTH_BIAS, in metres toward the
// light.
const DIRECTIONAL_SHADOW_DEPTH_BIAS:f32=0.02;
// Bevy's DirectionalLight::DEFAULT_SHADOW_NORMAL_BIAS, 1.8 texels along the
// normal, times SQRT_2 for the worst-case diagonal offset
// (crates/bevy_pbr/src/render/light.rs).
const DIRECTIONAL_SHADOW_NORMAL_BIAS:f32=2.5455844;
// A cascade's rectangle in its layer: the whole layer.
const DIRECTIONAL_SHADOW_BOUNDS:vec4<f32>=vec4(0.,0.,1.,1.);
// view::cascades::SHADOW_CASCADE_OVERLAP's twin: the share of a cascade's
// far bound's distance from the eye that the next cascade overlaps and the
// shading blends across.
const SHADOW_CASCADE_OVERLAP:f32=0.2;

// The cascades in use, at most the frame's, so a loop over them ends
// whatever the count says.
fn directional_shadow_cascades()->u32 {
 return min(frame.shadow_cascade_count,FRAME_SHADOW_CASCADES);
}

fn get_cascade_index(view_z:f32)->u32 {
 for(var i:u32=0u;i<directional_shadow_cascades();i=i+1u) {
  if -view_z<frame.shadow_cascades[i].far_bound {
   return i;
  }
 }
 return directional_shadow_cascades();
}

// Converts from world space to the uv position in the light's shadow map.
//
// The depth is stored in the return value's z coordinate. If the return value's
// w coordinate is 0.0, then we landed outside the shadow map entirely.
fn world_to_directional_light_local(cascade_index:u32,offset_position:vec4<f32>)->vec4<f32> {
 let cascade=frame.shadow_cascades[cascade_index];

 let offset_position_clip=cascade.clip_from_world*offset_position;
 if offset_position_clip.w<=0.0 {
  return vec4(0.0);
 }
 let offset_position_ndc=offset_position_clip.xyz/offset_position_clip.w;
 // No shadow outside the orthographic projection volume
 if any(offset_position_ndc.xy<vec2<f32>(-1.0)) || offset_position_ndc.z<0.0 || any(offset_position_ndc>vec3<f32>(1.0)) {
  return vec4(0.0);
 }

 // compute texture coordinates for shadow lookup, compensating for the Y-flip difference
 // between the NDC and texture coordinates
 let flip_correction=vec2<f32>(0.5,-0.5);
 let light_local=offset_position_ndc.xy*flip_correction+vec2<f32>(0.5,0.5);

 let depth=offset_position_ndc.z;

 return vec4(light_local,depth,1.0);
}

// The receiver at `frag_position` with `surface_normal`, offset by the
// cascade's sin(theta)-scaled normal bias along `surface_normal` and depth bias
// toward `toward_light`, in cascade `cascade_index`'s map: w is 0 outside it.
fn directional_cascade_local_dir(toward_light:vec3<f32>,cascade_index:u32,frag_position:vec3<f32>,surface_normal:vec3<f32>)->vec4<f32> {
 let texel_size=frame.shadow_cascades[cascade_index].texel_size;
 // The normal bias scales along the surface normal by sin(theta) and texel size.
 let offset_position=shadow_receiver_offset_directional(frag_position,surface_normal,toward_light,texel_size,DIRECTIONAL_SHADOW_NORMAL_BIAS,DIRECTIONAL_SHADOW_DEPTH_BIAS);
 return world_to_directional_light_local(cascade_index,vec4(offset_position,1.));
}

fn directional_cascade_local(light_id:u32,cascade_index:u32,frag_position:vec3<f32>,surface_normal:vec3<f32>)->vec4<f32> {
 let toward_light=normalize(frame.directional_lights[light_id].direction_to_light);
 return directional_cascade_local_dir(toward_light,cascade_index,frag_position,surface_normal);
}

// Godot's shadow_z_range: cascade `cascade_index`'s depth in metres, one
// over its orthographic projection's depth per metre.
fn directional_cascade_z_range(cascade_index:u32)->f32 {
 let clip_from_world=frame.shadow_cascades[cascade_index].clip_from_world;
 let depth_per_metre=vec3(clip_from_world[0].z,clip_from_world[1].z,clip_from_world[2].z);
 return inverseSqrt(dot(depth_per_metre,depth_per_metre));
}

// The depth the plane of a receiver with `surface_normal` gains per UV of
// cascade `cascade_index`'s map (receiver_plane_depth_slope): the same
// anywhere in it, as the map is orthographic with orthogonal light-space axes.
fn directional_cascade_plane_slope(cascade_index:u32,surface_normal:vec3<f32>)->vec2<f32> {
 let m=frame.shadow_cascades[cascade_index].clip_from_world;
 let row0=vec3(m[0].x,m[1].x,m[2].x);
 let row1=vec3(m[0].y,m[1].y,m[2].y);
 let row2=vec3(m[0].z,m[1].z,m[2].z);
 return receiver_plane_depth_slope(vec3(
  2.*dot(row0,surface_normal)/max(dot(row0,row0),RECEIVER_PLANE_EDGE_ON),
  -2.*dot(row1,surface_normal)/max(dot(row1,row1),RECEIVER_PLANE_EDGE_ON),
  dot(row2,surface_normal)/max(dot(row2,row2),RECEIVER_PLANE_EDGE_ON)
 ));
}

// The soft filter in cascade `cascade_index` for a light of `disc_radius`
// (Filament's directional estimate), along the plane of a receiver with
// `surface_normal`: the blockers within the disc radius times the
// receiver's metres from the near plane, and the penumbra the disc radius
// times the metres between receiver and blocker.
fn sample_directional_soft(cascade_index:u32,light_local:vec3<f32>,surface_normal:vec3<f32>,rotation:mat2x2<f32>,disc_radius:f32,map_size_f:vec2<f32>,inv_map_size:vec2<f32>,max_texel:vec2<i32>)->f32 {
 let cascade=frame.shadow_cascades[cascade_index];
 let m=cascade.clip_from_world;
 let row0=vec3(m[0].x,m[1].x,m[2].x);
 let row1=vec3(m[0].y,m[1].y,m[2].y);
 let row2=vec3(m[0].z,m[1].z,m[2].z);
 let inv_z_range_sq=dot(row2,row2);
 let z_range=inverseSqrt(inv_z_range_sq);
 // The map's width and height in metres.
 let map_metres=cascade.texel_size*map_size_f;
 let inv_map_metres=1./map_metres;
 // Reversed Z: the near plane is at depth 1.
 let receiver=(1.-light_local.z)*z_range;
 let search=disc_radius*receiver*inv_map_metres;
 let fixed=calculate_uv_offset_scale_jimenez_fourteen_sized(map_size_f,cascade.texel_size,frame.shadow_softness);
 // In an orthographic cascade, blocker depth <= 1 so receiver - blocker <= receiver,
 // meaning penumbra <= search always. When search <= fixed, Castano '13 is exact.
 if all(search<=fixed) {
  return sample_shadow_map_castano_thirteen_sized(directional_shadow_map,shadow_sampler,light_local.xy,light_local.z,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,map_size_f,inv_map_size);
 }
 // Orthogonal inverse-transpose of diag(0.5, -0.5, 1) * upper3x3(clip_from_world):
 // |row0|^2 = |row1|^2 = 4 / map_metres^2, |row2|^2 = inv_z_range_sq.
 let half_map_sq=0.5*map_metres*map_metres*inv_z_range_sq;
 let slope=receiver_plane_depth_slope(vec3(dot(row0,surface_normal)*half_map_sq.x,-dot(row1,surface_normal)*half_map_sq.y,dot(row2,surface_normal)));
 // Hardware 2x2 PCF pre-check skips the 16-tap blocker search and 16-tap Vogel
 // PCF on uniform sunlit and deeply shadowed interiors; skips the 4 diagonal
 // probes when the search radius is within 6 texels (matching local_shadow.wgsl).
 let search_texels=max(search.x*map_size_f.x,search.y*map_size_f.y);
 let precheck=shadow_soft_precheck_probes(directional_shadow_map,shadow_sampler,light_local.xy,light_local.z,slope,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,rotation,search,search_texels>6.0);
 if precheck>0.0 {
  return 1.0;
 }
 if precheck<0.0 {
  return 0.0;
 }
 let blockers=search_shadow_blockers_sized(directional_shadow_map,light_local.xy,light_local.z,slope,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,rotation,search,map_size_f,max_texel);
 var penumbra=vec2(0.);
 if blockers.y>0. {
  let blocker=(1.-blockers.x)*z_range;
  penumbra=disc_radius*(receiver-blocker)*inv_map_metres;
 }
 return sample_shadow_map_soft_sized(directional_shadow_map,shadow_sampler,light_local.xy,light_local.z,slope,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,rotation,fixed,penumbra,map_size_f,inv_map_size);
}

fn sample_directional_cascade_soft(toward_light:vec3<f32>,cascade_index:u32,frag_position:vec3<f32>,surface_normal:vec3<f32>,plane_normal:vec3<f32>,rotation:mat2x2<f32>,disc_radius:f32,map_size_f:vec2<f32>,inv_map_size:vec2<f32>,max_texel:vec2<i32>)->f32 {
 let light_local=directional_cascade_local_dir(toward_light,cascade_index,frag_position,surface_normal);
 if light_local.w==0.0 {
  return 1.0;
 }
 return sample_directional_soft(cascade_index,light_local.xyz,plane_normal,rotation,disc_radius,map_size_f,inv_map_size,max_texel);
}

fn sample_directional_cascade_fixed(toward_light:vec3<f32>,cascade_index:u32,frag_position:vec3<f32>,surface_normal:vec3<f32>,shadow_filtering:u32)->f32 {
 let light_local=directional_cascade_local_dir(toward_light,cascade_index,frag_position,surface_normal);
 if light_local.w==0.0 {
  return 1.0;
 }
 return sample_shadow_map(directional_shadow_map,shadow_sampler,light_local.xy,light_local.z,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,shadow_filtering);
}

// The camera's receivers: the cascade at the receiver's view depth, blended
// into the next across their overlap, with `shadow_filtering`. Not taken: a
// dithered choice of one of the two cascades across the overlap, which
// halves its fetches there but leaves a noise only TAA or FSR resolves,
// where SMAA and no antialiasing also run; Bevy blends both, as here (#953).
fn fetch_directional_shadow(light_id:u32,frag_position:vec3<f32>,surface_normal:vec3<f32>,view_z:f32,frag_coord_xy:vec2<f32>,shadow_filtering:u32)->f32 {
 let cascade_index=get_cascade_index(view_z);

 if cascade_index>=directional_shadow_cascades() {
  return 1.0;
 }

 let toward_light=normalize(frame.directional_lights[light_id].direction_to_light);
 let disc_radius=frame.directional_lights[light_id].disc_radius*frame.shadow_softness;
 let next_cascade_index=cascade_index+1u;
 var blend=0.0;
 if next_cascade_index<directional_shadow_cascades() {
  let this_far_bound=frame.shadow_cascades[cascade_index].far_bound;
  // view::cascades::next_near_bound: before the far bound even when it
  // lies behind the eye.
  let next_near_bound=this_far_bound-SHADOW_CASCADE_OVERLAP*abs(this_far_bound);
  if -view_z>=next_near_bound {
   blend=(-view_z-next_near_bound)/(this_far_bound-next_near_bound);
  }
 }

 let steps=select(1u,2u,blend>0.0);
 if soft_shadows_enabled && shadow_filtering==SHADOW_FILTER_SOFT && disc_radius>0. {
  let plane_normal=receiver_plane_normal(surface_normal,toward_light);
  let rotation=random_rotation_matrix(frag_coord_xy);
  let map_size_i=vec2<i32>(textureDimensions(directional_shadow_map));
  let map_size_f=vec2<f32>(map_size_i);
  let inv_map_size=1./map_size_f;
  let max_texel=map_size_i-1;
  var shadow=1.0;
  var next_shadow=1.0;
  for (var step=0u;step<steps;step++) {
   let idx=select(cascade_index,next_cascade_index,step!=0u);
   let s=sample_directional_cascade_soft(toward_light,idx,frag_position,surface_normal,plane_normal,rotation,disc_radius,map_size_f,inv_map_size,max_texel);
   if step==0u {
    shadow=s;
   } else {
    next_shadow=s;
   }
  }
  if blend>0.0 {
   shadow=mix(shadow,next_shadow,blend);
  }
  return shadow;
 }

 var shadow=1.0;
 var next_shadow=1.0;
 for (var step=0u;step<steps;step++) {
  let idx=select(cascade_index,next_cascade_index,step!=0u);
  let s=sample_directional_cascade_fixed(toward_light,idx,frag_position,surface_normal,shadow_filtering);
  if step==0u {
   shadow=s;
  } else {
   next_shadow=s;
  }
 }
 if blend>0.0 {
  shadow=mix(shadow,next_shadow,blend);
 }
 return shadow;
}

// Probe captures and ray hits, which have no camera depth: the first
// cascade whose map holds the receiver, filtered with the fixed kernel.
fn directional_shadow_at(light_id:u32,frag_position:vec3<f32>,surface_normal:vec3<f32>)->f32 {
 for(var cascade_index:u32=0u;cascade_index<directional_shadow_cascades();cascade_index=cascade_index+1u) {
  let light_local=directional_cascade_local(light_id,cascade_index,frag_position,surface_normal);
  if light_local.w!=0.0 {
   return sample_shadow_map(directional_shadow_map,shadow_sampler,light_local.xy,light_local.z,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,SHADOW_FILTER_GAUSSIAN);
  }
 }
 return 1.0;
}

// The camera's fog at `position`, `view_z` deep: the cascade at that depth,
// unoffset, and its fog tap.
fn directional_shadow_medium(position:vec3<f32>,view_z:f32)->f32 {
 let cascade_index=get_cascade_index(view_z);
 if cascade_index>=directional_shadow_cascades() {
  return 1.0;
 }
 let light_local=world_to_directional_light_local(cascade_index,vec4(position,1.));
 if light_local.w==0.0 {
  return 1.0;
 }
 return sample_shadow_map_fog(directional_shadow_map,light_local.xy,light_local.z,i32(cascade_index),DIRECTIONAL_SHADOW_BOUNDS,directional_cascade_z_range(cascade_index));
}

// Directional light `light_id`'s shadow at `receiver` (SHADOW_RECEIVER_*).
// The camera's surfaces see it at `pixel` (Bevy's selection by view depth,
// with their filter), its fog as Godot's fog does; a probe capture or ray
// hit sees the first cascade that holds it.
fn directional_shadow_visibility(light_id:u32,position:vec3<f32>,normal:vec3<f32>,pixel:vec2<f32>,receiver:u32)->f32 {
 if receiver!=SHADOW_RECEIVER_CAPTURE {
  let view_z=(view.view*vec4(position,1.)).z;
  if receiver==SHADOW_RECEIVER_MEDIUM {
   return directional_shadow_medium(position,view_z);
  }
  return fetch_directional_shadow(light_id,position,normal,view_z,pixel,shadow_filter(receiver));
 }
 return directional_shadow_at(light_id,position,normal);
}

// Directional light `index` (Frame.directional_lights)'s shadow at
// `receiver`, at its shadow opacity (shadow_opacity_visibility); 1 for a
// light without the frame's cascades or at or below the opacity cutoff,
// which looks up none. The camera's surfaces take it from the ray-traced
// shadow mask where its slot holds the light (camera_shadow_mask), which
// reaches beyond the cascades, where `masked`: the mask holds the camera
// surface's own side, so the other side of one that passes diffuse light
// through takes the cascades. There, too, they take the lesser of that and
// the contact mask's (camera_contact_shadow), as Godot b130438's scene
// shader takes `min(shadow, sscs_shadow)` before its shadow opacity; a
// program composes one contact provider, which only the lighting pass's
// reads while contact shadows run, the frame's directional light with
// cascades being the only one a frame has.
fn directional_light_shadow(index:u32,position:vec3<f32>,normal:vec3<f32>,pixel:vec2<f32>,receiver:u32,masked:bool)->f32 {
 let light=frame.directional_lights[index];
 if (light.flags&DIRECTIONAL_LIGHT_SHADOW)==0u || light.shadow_opacity<=SHADOW_OPACITY_CUTOFF {
  return 1.;
 }
 var shadow=SHADOW_MASK_NO_SLOT;
 var contact=1.;
 if masked && receiver==SHADOW_RECEIVER_CAMERA {
  contact=camera_contact_shadow(pixel);
  if contact<=0. {
   return shadow_opacity_visibility(0.,light.shadow_opacity);
  }
  shadow=camera_shadow_mask(SHADOW_MASK_DIRECTIONAL,pixel);
 }
 if shadow<0. {
  shadow=directional_shadow_visibility(index,position,normal,pixel,receiver);
 }
 return shadow_opacity_visibility(min(shadow,contact),light.shadow_opacity);
}
