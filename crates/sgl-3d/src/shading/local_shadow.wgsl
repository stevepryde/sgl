// Local-light shadows: a scene light's faces in the local-light shadow atlas
// (`local_shadow_atlas`), where `local_shadows` places them, filtered with
// the shared shadow filters (shadow_sampling.wgsl). Reads `frame`,
// `local_shadows`, `local_shadow_atlas` and `shadow_sampler`.
//
// The receiver offsets are Bevy 9d12036's crates/bevy_pbr/src/render/
// shadows.wesl fetch_point_shadow and fetch_spot_shadow, MIT OR Apache-2.0
// (src/LICENSE-bevy.txt), through shadow_receiver_offset. Changes: a cube's
// faces lie in the 2D atlas rather than a cube map, so, as Wicked Engine
// filters its atlas's cube faces, they take the 2D filters and with them
// Bevy's spot biases and texel size, which Bevy tunes for those filters;
// Bevy's point biases go with its cube-map filter. The cube's depth is the
// faces' finite reversed-Z projection rather than an infinite one.
//
// A cube's face lookup is Wicked Engine 4323a33's
// WickedEngine/shaders/globals.hlsli cubemap_to_uv, and its clamp to the
// face's texels shadowHF.hlsli's shadow_border_clamp, MIT
// (src/LICENSE-wicked.txt). Wicked's faces are left-handed views; SGL's are
// right-handed (View::local_shadow_face), which store each face flipped
// vertically, so local_shadow_cube_lookup negates cubemap_to_uv's v.
//
// The camera's soft filter (shadow_sampling.wgsl) follows Godot b130438's
// omni and spot soft shadows
// (servers/rendering/renderer_rd/shaders/scene_forward_lights_inc.glsl,
// MIT, src/LICENSE-godot.txt): the penumbra is the light's radius times
// (receiver - blocker) / blocker at the receiver, a spot's taps lie on its
// face, clamped to it, and a cube's in the plane across the direction to
// its light. The search covers the light's radius at the receiver, as
// Godot, Bevy 9d12036 (shadow_sampling.wesl) and Filament ef1a133's
// perspective path (surface_shadowing.fs) search. Changes: a cube's taps
// are looked up each in its own face of the atlas, at its own depth, where
// Godot's are directions into a dual paraboloid, and its blockers'
// distances are averaged as fractions of their taps' own, since its faces
// measure depth along different axes.
//
// The soft filter's taps follow the receiver's plane (shadow_sampling.wgsl's
// receiver plane depth bias, no steeper than receiver_plane_normal
// allows). A spot's face is a perspective map, whose
// depth is affine in its UV across a plane, so the slope at the receiver
// is the plane's across the face (local_shadow_spot_plane_slope). A cube's
// taps are compared each at the plane's point on its own ray from the
// light (local_shadow_plane_depth), which is the same bias without a slope
// per face; its search's taps no farther from the light than the receiver,
// as the 2D search's (shadow_plane_blocker, D-124). An unoccluded 45 degree slope 4 m below a spot or point light
// of radius 0.7 to 1 m reads 1 (a spot 0.997 to 0.91 and a point light as
// low as 0.992 at the receiver's one depth, #841).
//
// A light draws only the faces it needs (LocalShadow.faces): a wide spot
// the cube faces its cone reaches, a rectangle those that see in front of
// it. Its others keep whatever their slots last held, so a lookup or a tap
// there finds no caster, as a lookup past the faces' far plane at the
// light's range finds none beyond the casters drawn there: its depth stops
// at that plane, where a receiver its normal offset carries past the range
// takes the shadow at the range.
//
// Limit, shared with those engines. Projected from the light's centre, a
// caster b metres from a light of radius R can hide part of it from a
// receiver D metres away anywhere within R (D - b) / b of the receiver,
// which is R only at b = D / 2: a caster nearer the light than half way
// casts a penumbra wider than the search reaches, whose lit side is cut
// off about R from its hard edge (a 0.2 m spot 4 m above the floor and an
// edge 1 m below it: lit from 0.25 m out, where the penumbra reaches
// 0.6 m).

// Bevy's SpotLight::DEFAULT_SHADOW_DEPTH_BIAS, in metres toward the light.
const SPOT_SHADOW_DEPTH_BIAS:f32=0.02;
// Bevy's SpotLight::DEFAULT_SHADOW_NORMAL_BIAS, 1.8 texels along the
// normal, times SQRT_2 for the worst-case diagonal offset
// (crates/bevy_pbr/src/render/light.rs).
const SPOT_SHADOW_NORMAL_BIAS:f32=2.5455844;
// Bevy's SPOT_SHADOW_TEXEL_SIZE (shadow_sampling.wesl): the texel size its
// spot lights' temporal filter takes.
const SPOT_SHADOW_TEXEL_SIZE:f32=0.0134277345;
// Wicked's shadow_border_clamp border, in atlas texels: a kernel's taps
// stay this far inside their face.
const LOCAL_SHADOW_BORDER:f32=0.75;

// Wicked's cubemap_to_uv, with its names and order: the face a direction
// from a cube's light falls in (z, View::local_shadow_face's order) and
// where on the face (xy in [0,1], with v as Wicked's left-handed faces
// store it).
fn cubemap_to_uv(r:vec3<f32>)->vec3<f32> {
 var faceIndex=0.;
 let absr=abs(r);
 var uvw=vec3(0.);
 if absr.x>absr.y && absr.x>absr.z {
  // x major
  let negx=step(r.x,0.);
  uvw=vec3(r.zy,absr.x)*vec3(mix(-1.,1.,negx),-1.,1.);
  faceIndex=negx;
 } else if absr.y>absr.z {
  // y major
  let negy=step(r.y,0.);
  uvw=vec3(r.xz,absr.y)*vec3(1.,mix(1.,-1.,negy),1.);
  faceIndex=2.+negy;
 } else {
  // z major
  let negz=step(r.z,0.);
  uvw=vec3(r.xy,absr.z)*vec3(mix(1.,-1.,negz),-1.,1.);
  faceIndex=4.+negz;
 }
 return vec3((uvw.xy/uvw.z+1.)*.5,faceIndex);
}
// The atlas UV of face `face`'s top-left corner in a light's shadow.
fn local_shadow_corner(shadow:LocalShadow,face:u32)->vec2<f32> {
 let pair=shadow.corners[face/2u];
 return select(pair.xy,pair.zw,(face&1u)==1u);
}
// The atlas rectangle a kernel's taps stay in on the face at `corner`, with
// precomputed `border` in UV.
fn local_shadow_bounds_border(shadow:LocalShadow,corner:vec2<f32>,border:f32)->vec4<f32> {
 return vec4(corner+vec2(border),corner+vec2(shadow.size-border));
}
fn local_shadow_bounds(shadow:LocalShadow,corner:vec2<f32>)->vec4<f32> {
 let border=LOCAL_SHADOW_BORDER/f32(textureDimensions(local_shadow_atlas).x);
 return local_shadow_bounds_border(shadow,corner,border);
}
// The reversed-Z depth of a point `distance` metres along a face's axis
// from a light reaching `range`, no deeper than the far plane at the range,
// and its inverse.
fn local_shadow_depth(shadow:LocalShadow,range:f32,distance:f32)->f32 {
 return max(shadow.near*(range-distance)/((range-shadow.near)*distance),0.);
}
fn local_shadow_distance(shadow:LocalShadow,range:f32,depth:f32)->f32 {
 return shadow.near*range/(depth*(range-shadow.near)+shadow.near);
}
// Where a point is looked up in the atlas: its atlas UV, its depth, its
// face's rectangle (local_shadow_bounds), and whether the light draws that
// face; one it does not holds no caster.
struct LocalShadowLookup {
 uv:vec2<f32>,
 depth:f32,
 bounds:vec4<f32>,
 drawn:bool,
}
// The cube lookup of the point `frag_ls` from a cube's light reaching
// `range`, beyond its near plane: its face, where on it, and its depth,
// with precomputed `border`.
fn local_shadow_cube_lookup_border(shadow:LocalShadow,range:f32,frag_ls:vec3<f32>,border:f32)->LocalShadowLookup {
 let major_axis_magnitude=max(abs(frag_ls.x),max(abs(frag_ls.y),abs(frag_ls.z)));
 let uv_slice=cubemap_to_uv(frag_ls);
 let face=u32(uv_slice.z);
 let corner=local_shadow_corner(shadow,face);
 let face_uv=vec2(uv_slice.x,1.-uv_slice.y);
 return LocalShadowLookup(corner+face_uv*shadow.size,local_shadow_depth(shadow,range,major_axis_magnitude),local_shadow_bounds_border(shadow,corner,border),(shadow.faces&(1u<<face))!=0u);
}
fn local_shadow_cube_lookup(shadow:LocalShadow,range:f32,frag_ls:vec3<f32>)->LocalShadowLookup {
 let border=LOCAL_SHADOW_BORDER/f32(textureDimensions(local_shadow_atlas).x);
 return local_shadow_cube_lookup_border(shadow,range,frag_ls,border);
}
// The depth the plane of a receiver at `clip` on a spot's face, with
// `normal`, gains per atlas UV (receiver_plane_depth_slope).
fn local_shadow_spot_plane_slope(shadow:LocalShadow,clip:vec4<f32>,normal:vec3<f32>)->vec2<f32> {
 let across=receiver_plane_directions(normal);
 let ndc=clip.xyz/clip.w;
 let first=shadow.clip_from_world*vec4(across[0],0.);
 let second=shadow.clip_from_world*vec4(across[1],0.);
 // The face's atlas UV and depth per unit of NDC, as its lookup takes them.
 let scale=vec3(vec2(.5,-.5)*shadow.size,1.);
 // NDC's derivative along each direction, times clip.w, which both share.
 return receiver_plane_depth_slope(cross((first.xyz-ndc*first.w)*scale,(second.xyz-ndc*second.w)*scale));
}
// Perspective local soft-shadow bounds:
// - Shadowed early-out requires every checked blocker to lie at >= 0.55 of the
//   receiver distance so its penumbra fits inside the regular-octagon
//   precheck's 0.910 * search inradius (D / 1.910 = 0.5236 D).
// - Perspective penumbra expansion above light_radius is capped at 2.25x on
//   the shadowed side (rho >= 0.5) and tapers smoothly to 1.0x as blocker
//   coverage rho -> <= 2/16 on the lit rim, eliminating both unbounded filter
//   radii from close fixtures and k = 1 -> 0 lit-side visibility cliffs.
const SOFT_SHADOW_DARK_EARLY_OUT_RATIO:f32=0.55;
const SOFT_SHADOW_MAX_PENUMBRA_RATIO:f32=2.25;

fn local_soft_penumbra(light_radius:f32,f_eff:f32,blocker_count:f32)->f32 {
 let raw=light_radius*(1.0-f_eff)/max(f_eff,1e-3);
 let rho=blocker_count*(1.0/f32(SOFT_SHADOW_TAPS));
 let max_ratio=mix(1.0,SOFT_SHADOW_MAX_PENUMBRA_RATIO,smoothstep(0.125,0.5,rho));
 return min(raw,light_radius*max_ratio);
}

// The soft filter on a spot's face for a light of `light_radius` metres,
// along the receiver's plane (`slope`): the blockers within the light's
// radius at the receiver, weighted by receiver-proximity f^2 so contact
// casters dominate over fixtures near the bulb, and Godot's penumbra
// constrained by `local_soft_penumbra`.
fn local_shadow_spot_soft(shadow:LocalShadow,range:f32,lookup:LocalShadowLookup,slope:vec2<f32>,pixel:vec2<f32>,light_radius:f32)->f32 {
 let map_size_i=vec2<i32>(textureDimensions(local_shadow_atlas));
 let map_size_f=vec2<f32>(map_size_i);
 let inv_map_size=1./map_size_f;
 let max_texel=map_size_i-1;
 let receiver=local_shadow_distance(shadow,range,lookup.depth);
 // Atlas UV per metre at the receiver.
 let uv_per_metre=inv_map_size/(shadow.texel_scale*receiver);
 let search=light_radius*uv_per_metre;
 let rotation=random_rotation_matrix(pixel);
 let precheck=shadow_soft_precheck(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,slope,0,lookup.bounds,rotation,search);
 if precheck>0.0 {
  return 1.0;
 }
 if precheck<0.0 {
  // For perspective spot lights, penumbra exceeds the precheck octagon's
  // 0.910 * search inradius when blocker < 0.5236 * receiver; only early-out
  // 0 when center plus all four outer cardinal blockers lie >= 0.55 * receiver.
  let max_safe_depth=local_shadow_depth(shadow,range,SOFT_SHADOW_DARK_EARLY_OUT_RATIO*receiver);
  let r0=rotation[0]*(SOFT_SHADOW_OUTER_PROBE*search);
  let r1=rotation[1]*(SOFT_SHADOW_OUTER_PROBE*search);
  let b0=shadow_blocker_texel_sized(local_shadow_atlas,clamp(lookup.uv,lookup.bounds.xy,lookup.bounds.zw),lookup.depth,0,map_size_f,max_texel);
  let b1=shadow_plane_blocker_sized(local_shadow_atlas,lookup.uv,r0,lookup.depth,slope,0,lookup.bounds,map_size_f,max_texel);
  let b2=shadow_plane_blocker_sized(local_shadow_atlas,lookup.uv,-r0,lookup.depth,slope,0,lookup.bounds,map_size_f,max_texel);
  let b3=shadow_plane_blocker_sized(local_shadow_atlas,lookup.uv,r1,lookup.depth,slope,0,lookup.bounds,map_size_f,max_texel);
  let b4=shadow_plane_blocker_sized(local_shadow_atlas,lookup.uv,-r1,lookup.depth,slope,0,lookup.bounds,map_size_f,max_texel);
  if b0.y>0. && b1.y>0. && b2.y>0. && b3.y>0. && b4.y>0. &&
     b0.x<=max_safe_depth && b1.x<=max_safe_depth && b2.x<=max_safe_depth && b3.x<=max_safe_depth && b4.x<=max_safe_depth {
   return 0.0;
  }
 }
 let scaled_search=mat2x2(rotation[0]*search,rotation[1]*search);
 var weighted_f=0.0;
 var weight_sum=0.0;
 var blocker_count=0.0;
 for(var tap=0u;tap<SOFT_SHADOW_TAPS;tap++) {
  let offset=scaled_search*vogel_offset(tap);
  let uv=clamp(lookup.uv+offset,lookup.bounds.xy,lookup.bounds.zw);
  let plane_depth=max(lookup.depth,receiver_plane_depth(lookup.depth,slope,uv-lookup.uv));
  let blocker=shadow_blocker_texel_sized(local_shadow_atlas,uv,plane_depth,0,map_size_f,max_texel);
  if blocker.y>0. {
   let tap_receiver=local_shadow_distance(shadow,range,plane_depth);
   let blocker_dist=local_shadow_distance(shadow,range,blocker.x);
   let f=clamp(blocker_dist/max(tap_receiver,1e-4),1e-3,1.0);
   let w=f*f;
   weighted_f+=f*w;
   weight_sum+=w;
   blocker_count+=1.0;
  }
 }
 var penumbra=vec2(0.);
 if blocker_count>0. {
  let f_eff=weighted_f/weight_sum;
  penumbra=local_soft_penumbra(light_radius,f_eff,blocker_count)*uv_per_metre;
 }
 let fixed=calculate_uv_offset_scale_jimenez_fourteen_sized(map_size_f,SPOT_SHADOW_TEXEL_SIZE,frame.shadow_softness);
 return sample_shadow_map_soft_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,slope,0,lookup.bounds,rotation,fixed,penumbra,map_size_f,inv_map_size);
}
// The depth of the receiver's plane on the ray from a cube's light through
// a point `distance` metres along its face's axis, where the plane lies
// `nearer` the light there, as a share of the receiver's distance (below
// 0, farther): the ray meets it 1 / (1 + nearer) of the way to the point,
// or no farther than the light reaches, where the map holds nothing beyond.
fn local_shadow_plane_depth(shadow:LocalShadow,range:f32,distance:f32,nearer:f32)->f32 {
 return local_shadow_depth(shadow,range,distance/max(1.+nearer,distance/range));
}
// One cube hardware 2x2 PCF tap at `disc` in the plane across the direction
// to the light, compared along the receiver's plane and no farther from the
// light than the receiver (D-124).
fn local_shadow_cube_probe_tap(shadow:LocalShadow,range:f32,frag_ls:vec3<f32>,inv_frag_len:f32,tangent:vec3<f32>,bitangent:vec3<f32>,slope:vec2<f32>,disc:vec2<f32>,border:f32)->f32 {
 let tap_ls=frag_ls+tangent*disc.x+bitangent*disc.y;
 let tap_lookup=local_shadow_cube_lookup_border(shadow,range,tap_ls,border);
 if !tap_lookup.drawn {
  return 1.;
 }
 let across=local_shadow_distance(shadow,range,tap_lookup.depth);
 let nearer=max(dot(slope,disc),length(tap_ls)*inv_frag_len-1.);
 return sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,tap_lookup.uv,local_shadow_plane_depth(shadow,range,across,nearer),0,tap_lookup.bounds);
}
// Whether a cube blocker tap at `disc` is occluded by a caster at least
// SOFT_SHADOW_DARK_EARLY_OUT_RATIO of the tap's distance from the light.
fn local_shadow_cube_safe_dark_tap(shadow:LocalShadow,range:f32,frag_ls:vec3<f32>,inv_frag_len:f32,tangent:vec3<f32>,bitangent:vec3<f32>,slope:vec2<f32>,disc:vec2<f32>,border:f32,map_size_f:vec2<f32>,max_texel:vec2<i32>)->bool {
 let tap_ls=frag_ls+tangent*disc.x+bitangent*disc.y;
 let tap_lookup=local_shadow_cube_lookup_border(shadow,range,tap_ls,border);
 if !tap_lookup.drawn {
  return false;
 }
 let across=local_shadow_distance(shadow,range,tap_lookup.depth);
 let nearer=max(dot(slope,disc),length(tap_ls)*inv_frag_len-1.);
 let plane_depth=local_shadow_plane_depth(shadow,range,across,nearer);
 let blocker=shadow_blocker_texel_sized(local_shadow_atlas,clamp(tap_lookup.uv,tap_lookup.bounds.xy,tap_lookup.bounds.zw),plane_depth,0,map_size_f,max_texel);
 if blocker.y<=0. {
  return false;
 }
 let tap_receiver=local_shadow_distance(shadow,range,plane_depth);
 return local_shadow_distance(shadow,range,blocker.x)>=SOFT_SHADOW_DARK_EARLY_OUT_RATIO*tap_receiver;
}
// The soft filter of a cube for a light of `light_radius` metres, at the
// point `frag_ls` from it that `lookup` looks up, on a receiver with
// `normal`: the spiral turned in the plane across the direction to the
// light (Godot's basis), each tap looked up in its own face and compared
// at the depth of the receiver's plane on its ray. Blockers within the
// light's radius at the receiver give a receiver-proximity f^2-weighted
// penumbra constrained by `local_soft_penumbra`; within the fixed filter's
// radius, or with none, it is the fixed filter.
fn local_shadow_cube_soft(shadow:LocalShadow,range:f32,frag_ls:vec3<f32>,normal:vec3<f32>,lookup:LocalShadowLookup,pixel:vec2<f32>,light_radius:f32)->f32 {
 let map_size_i=vec2<i32>(textureDimensions(local_shadow_atlas));
 let map_size_f=vec2<f32>(map_size_i);
 let inv_map_size=1./map_size_f;
 let max_texel=map_size_i-1;
 let border=LOCAL_SHADOW_BORDER*inv_map_size.x;
 let frag_len=length(frag_ls);
 let inv_frag_len=1./frag_len;
 let direction=frag_ls*inv_frag_len;
 let v0=select(vec3(0.,1.,0.),vec3(0.,0.,1.),abs(direction.z)<.999);
 let tangent=normalize(cross(v0,direction));
 let bitangent=cross(tangent,direction);
 let rotation=random_rotation_matrix(pixel);
 // The share of the receiver's distance by which its plane nears the light
 // per metre across the direction to it (receiver_plane_depth_slope, in
 // the taps' frame: the two directions across, then toward the light).
 let slope=receiver_plane_depth_slope(vec3(dot(normal,tangent),dot(normal,bitangent),-dot(normal,direction)))*inv_frag_len;
 // Regular-octagon hardware 2x2 PCF pre-check across the search disc.
 let r0=rotation[0]*(SOFT_SHADOW_OUTER_PROBE*light_radius);
 let r1=rotation[1]*(SOFT_SHADOW_OUTER_PROBE*light_radius);
 var precheck=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds);
 precheck+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,r0,border);
 precheck+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,-r0,border);
 precheck+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,r1,border);
 precheck+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,-r1,border);
 let center_dist=local_shadow_distance(shadow,range,lookup.depth);
 if precheck<=0.0 || precheck>=5.0 {
  let d0=(rotation[0]+rotation[1])*(SOFT_SHADOW_OUTER_DIAG*light_radius);
  let d1=(rotation[0]-rotation[1])*(SOFT_SHADOW_OUTER_DIAG*light_radius);
  var diag=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,d0,border);
  diag+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,-d0,border);
  diag+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,d1,border);
  diag+=local_shadow_cube_probe_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,-d1,border);
  if precheck>=5.0 && diag>=4.0 {
   return 1.0;
  }
  if precheck<=0.0 && diag<=0.0 {
   let center_blocker=shadow_blocker_texel_sized(local_shadow_atlas,clamp(lookup.uv,lookup.bounds.xy,lookup.bounds.zw),lookup.depth,0,map_size_f,max_texel);
   if center_blocker.y>0. &&
      local_shadow_distance(shadow,range,center_blocker.x)>=SOFT_SHADOW_DARK_EARLY_OUT_RATIO*center_dist &&
      local_shadow_cube_safe_dark_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,r0,border,map_size_f,max_texel) &&
      local_shadow_cube_safe_dark_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,-r0,border,map_size_f,max_texel) &&
      local_shadow_cube_safe_dark_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,r1,border,map_size_f,max_texel) &&
      local_shadow_cube_safe_dark_tap(shadow,range,frag_ls,inv_frag_len,tangent,bitangent,slope,-r1,border,map_size_f,max_texel) {
    return 0.0;
   }
  }
 }
 // Each blocker's distance from the light over its tap's, along the tap's
 // face's axis, weighted by f^2 so contact casters dominate over close light
 // fixtures; a tap in a face not drawn finds none.
 let scaled_search=mat2x2(rotation[0]*light_radius,rotation[1]*light_radius);
 var weighted_f=0.0;
 var weight_sum=0.0;
 var blocker_count=0.0;
 for(var tap=0u;tap<SOFT_SHADOW_TAPS;tap++) {
  let disc=scaled_search*vogel_offset(tap);
  let tap_ls=frag_ls+tangent*disc.x+bitangent*disc.y;
  let tap_lookup=local_shadow_cube_lookup_border(shadow,range,tap_ls,border);
  if !tap_lookup.drawn {
   continue;
  }
  let across=local_shadow_distance(shadow,range,tap_lookup.depth);
  // Along the plane, but no farther from the light than the receiver
  // (shadow_plane_blocker): the tap's ray is that far from the light
  // |frag_ls| / |tap_ls| of the way to the tap.
  let nearer=max(dot(slope,disc),length(tap_ls)*inv_frag_len-1.);
  let plane_depth=local_shadow_plane_depth(shadow,range,across,nearer);
  let blocker=shadow_blocker_texel_sized(local_shadow_atlas,clamp(tap_lookup.uv,tap_lookup.bounds.xy,tap_lookup.bounds.zw),plane_depth,0,map_size_f,max_texel);
  if blocker.y>0. {
   let tap_receiver=local_shadow_distance(shadow,range,plane_depth);
   let blocker_dist=local_shadow_distance(shadow,range,blocker.x);
   let f=clamp(blocker_dist/max(tap_receiver,1e-4),1e-3,1.0);
   let w=f*f;
   weighted_f+=f*w;
   weight_sum+=w;
   blocker_count+=1.0;
  }
 }
 // The radii in metres at the receiver.
 let metres_per_texel=shadow.texel_scale*center_dist;
 let metres_per_uv=metres_per_texel*map_size_f.x;
 let fixed=calculate_uv_offset_scale_jimenez_fourteen_sized(map_size_f,SPOT_SHADOW_TEXEL_SIZE,frame.shadow_softness).x*metres_per_uv;
 var penumbra=0.;
 if blocker_count>0. {
  let f_eff=weighted_f/weight_sum;
  penumbra=local_soft_penumbra(light_radius,f_eff,blocker_count);
 }
 let radius=soft_shadow_radius(vec2(fixed),vec2(penumbra)).x;
 if radius<=fixed {
  return sample_shadow_map_castano_thirteen_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds,map_size_f,inv_map_size);
 }
 // A tap in a face not drawn is lit.
 let scaled_filter=mat2x2(rotation[0]*radius,rotation[1]*radius);
 var sum=0.;
 for(var tap=0u;tap<SOFT_SHADOW_TAPS;tap++) {
  let disc=scaled_filter*vogel_offset(tap);
  let tap_lookup=local_shadow_cube_lookup_border(shadow,range,frag_ls+tangent*disc.x+bitangent*disc.y,border);
  if !tap_lookup.drawn {
   sum+=1.;
   continue;
  }
  let across=local_shadow_distance(shadow,range,tap_lookup.depth);
  sum+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,tap_lookup.uv,local_shadow_plane_depth(shadow,range,across,dot(slope,disc)),0,tap_lookup.bounds);
 }
 let radius_texels=radius/max(metres_per_texel,1e-6);
 if radius_texels>SOFT_SHADOW_WIDE_START_TEXELS {
  let w_wide=smoothstep(SOFT_SHADOW_WIDE_START_TEXELS,SOFT_SHADOW_WIDE_FULL_TEXELS,radius_texels);
  var sum_wide=0.;
  for(var tap=0u;tap<SOFT_SHADOW_TAPS;tap++) {
   let disc=-(scaled_filter*vogel_offset(tap));
   let tap_lookup=local_shadow_cube_lookup_border(shadow,range,frag_ls+tangent*disc.x+bitangent*disc.y,border);
   if !tap_lookup.drawn {
    sum_wide+=1.;
    continue;
   }
   let across=local_shadow_distance(shadow,range,tap_lookup.depth);
   sum_wide+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,tap_lookup.uv,local_shadow_plane_depth(shadow,range,across,dot(slope,disc)),0,tap_lookup.bounds);
  }
  return (sum+w_wide*sum_wide)/(f32(SOFT_SHADOW_TAPS)*(1.0+w_wide));
 }
 return sum/f32(SOFT_SHADOW_TAPS);
}
// The fraction of scene light `index`, at `light_position`, `light_radius`
// metres in radius and reaching `range`, that reaches `receiver`
// (SHADOW_RECEIVER_*) at `world` with geometry normal `normal` past its
// shadow's casters; 1 for a light without a shadow. The camera's surfaces
// and fog sample the frame's atlas at `pixel`; probe captures and ray hits
// sample its static layers, where it has them. The camera's soft filter
// widens to the penumbra of a light of nonzero radius.
fn local_shadow_visibility(index:u32,light_position:vec3<f32>,light_radius:f32,range:f32,world:vec3<f32>,normal:vec3<f32>,pixel:vec2<f32>,receiver:u32)->f32 {
 if index>=arrayLength(&local_shadows) {
  return 1.;
 }
 let shadow=local_shadows[index];
 if shadow.kind==LOCAL_SHADOW_NONE || (receiver==SHADOW_RECEIVER_CAPTURE && shadow.layers==0u) {
  return 1.;
 }
 let surface_to_light=light_position-world;
 let toward_light=normalize(surface_to_light);
 let shadow_filtering=shadow_filter(receiver);
 let soft_radius=light_radius*frame.shadow_softness;
 let soft=shadow_filtering==SHADOW_FILTER_SOFT && soft_radius>0.;
 var lookup:LocalShadowLookup;
 if shadow.kind==LOCAL_SHADOW_CUBE {
  // The texel size grows with the distance along the face's axis.
  let distance_to_light=max(abs(surface_to_light.x),max(abs(surface_to_light.y),abs(surface_to_light.z)));
  let offset_position=shadow_receiver_offset(world,normal,toward_light,shadow.texel_scale*distance_to_light,SPOT_SHADOW_NORMAL_BIAS,SPOT_SHADOW_DEPTH_BIAS);
  let frag_ls=offset_position-light_position;
  let major_axis_magnitude=max(abs(frag_ls.x),max(abs(frag_ls.y),abs(frag_ls.z)));
  // A receiver inside the near plane has no represented occlusion interval.
  if major_axis_magnitude<=shadow.near {
   return 1.;
  }
  lookup=local_shadow_cube_lookup(shadow,range,frag_ls);
  if !lookup.drawn {
   return 1.;
  }
  if soft {
   return local_shadow_cube_soft(shadow,range,frag_ls,receiver_plane_normal(normal,toward_light),lookup,pixel,soft_radius);
  }
 } else {
  // The spot face's w is the distance along the spot's direction.
  let distance_to_light=(shadow.clip_from_world*vec4(world,1.)).w;
  let offset_position=shadow_receiver_offset(world,normal,toward_light,shadow.texel_scale*distance_to_light,SPOT_SHADOW_NORMAL_BIAS,SPOT_SHADOW_DEPTH_BIAS);
  let clip=shadow.clip_from_world*vec4(offset_position,1.);
  if clip.w<=0. {
   return 1.;
  }
  let ndc=clip.xyz/clip.w;
  let face_uv=ndc.xy*vec2(.5,-.5)+vec2(.5);
  let corner=local_shadow_corner(shadow,0u);
  // No deeper than the far plane at the range (local_shadow_depth).
  lookup=LocalShadowLookup(corner+face_uv*shadow.size,max(ndc.z,0.),local_shadow_bounds(shadow,corner),true);
  if soft {
   return local_shadow_spot_soft(shadow,range,lookup,local_shadow_spot_plane_slope(shadow,clip,receiver_plane_normal(normal,toward_light)),pixel,soft_radius);
  }
 }
 return sample_shadow_map(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds,shadow_filtering);
}
