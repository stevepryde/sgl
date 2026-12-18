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
// vertically, so local_shadow_cube_face negates cubemap_to_uv's v.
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
// measure depth along different axes. The search takes SOFT_SHADOW_TAPS
// and the filter SOFT_SHADOW_TAPS (blending an antipodal second ring only
// above SOFT_SHADOW_WIDE_START_TEXELS to keep wide penumbrae unstippled,
// shadow_sampling.wgsl).
//
// The soft filter's taps follow the receiver's plane (shadow_sampling.wgsl's
// receiver plane depth bias, no steeper than receiver_plane_normal
// allows). A spot's face is a perspective map, whose
// depth is affine in its UV across a plane, so the slope at the receiver
// is the plane's across the face (local_shadow_spot_plane_slope). A cube's
// taps are compared each at the plane's point on its own ray from the
// light (local_shadow_plane_distance), which is the same bias without a slope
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

// The soft filter's taps for a local light: its blocker search's and its
// PCF filter's, vogel_offset's whole disc; compile-time bounds of their
// loops (AR-12).
const LOCAL_SOFT_BLOCKER_TAPS:u32=16u;
const LOCAL_SOFT_PCF_TAPS:u32=16u;
// The first taps of a Vogel disc are a Vogel disc of their own, the square
// root of their share of the taps in radius: what spreads the blocker
// search's over its whole disc.
const LOCAL_SOFT_BLOCKER_SPREAD:f32=sqrt(f32(SOFT_SHADOW_TAPS)/f32(LOCAL_SOFT_BLOCKER_TAPS));
// The soft filter's widest radius, in atlas texels, up to which its
// pre-check takes no diagonal taps. The search disc reaches at most 0.3 of
// its radius beyond the square of the four cardinal taps, and its radius is
// 1 / SOFT_SHADOW_MAX_PENUMBRA_RATIO of the widest: here within 0.8 of a
// texel, which a cardinal tap's 2x2 texels reach.
const LOCAL_SOFT_DIAGONAL_TEXELS:f32=6.;

// Wicked's cubemap_to_uv, with its names and order: the face a direction
// from a cube's light falls in (z, View::local_shadow_face's order), where
// on the face (xy in [0,1], with v as Wicked's left-handed faces store it)
// and, for its callers, how far along the face's axis it reaches (w).
fn cubemap_to_uv(r:vec3<f32>)->vec4<f32> {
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
 return vec4((uvw.xy/uvw.z+1.)*.5,faceIndex,uvw.z);
}
// The atlas UV of face `face`'s top-left corner in a light's shadow.
fn local_shadow_corner(shadow:LocalShadow,face:u32)->vec2<f32> {
 let pair=shadow.corners[face/2u];
 return select(pair.xy,pair.zw,(face&1u)==1u);
}
// What every local light's shadow lookup at one pixel shares, found once a
// pixel rather than once a light (local_shadow_pixel): the atlas's size in
// texels, its inverse and its last texel, the kernels' border in atlas UV
// (LOCAL_SHADOW_BORDER), and the pixel coordinates for lazily computing the
// soft filter's Hilbert rotation only if a soft-shadowed light actually runs.
struct LocalShadowPixel {
 map_size:vec2<f32>,
 inv_map_size:vec2<f32>,
 max_texel:vec2<i32>,
 border:f32,
 pixel:vec2<f32>,
 rotation:mat2x2<f32>,
 has_rotation:bool,
}
// The lookups' shared values for `receiver` (SHADOW_RECEIVER_*) seen at
// `pixel`. Defers Hilbert + sin/cos rotation to the first soft-shadowed light
// that actually executes, then reuses it across subsequent soft lights.
fn local_shadow_pixel(pixel:vec2<f32>,receiver:u32)->LocalShadowPixel {
 let size=vec2<i32>(textureDimensions(local_shadow_atlas));
 let map_size=vec2<f32>(size);
 let inv_map_size=1./map_size;
 return LocalShadowPixel(map_size,inv_map_size,size-1,LOCAL_SHADOW_BORDER*inv_map_size.x,pixel,mat2x2(vec2(1.,0.),vec2(0.,1.)),false);
}
fn local_shadow_rotation(shadow_pixel:ptr<function,LocalShadowPixel>)->mat2x2<f32> {
 if !(*shadow_pixel).has_rotation {
  (*shadow_pixel).rotation=random_rotation_matrix((*shadow_pixel).pixel);
  (*shadow_pixel).has_rotation=true;
 }
 return (*shadow_pixel).rotation;
}
// The atlas rectangle a kernel's taps stay in on the face at `corner`, with
// `border` in UV (LocalShadowPixel.border).
fn local_shadow_bounds(shadow:LocalShadow,corner:vec2<f32>,border:f32)->vec4<f32> {
 return vec4(corner+vec2(border),corner+vec2(shadow.size-border));
}
// Precomputed projection constants for local_shadow_depth / local_shadow_distance:
// depth(d) = max(k_a / d - k_b, 0), distance(z) = k_a / (z + k_b).
fn local_shadow_depth_k(shadow:LocalShadow,range:f32)->vec2<f32> {
 let inv_span=shadow.near/(range-shadow.near);
 return vec2(inv_span*range,inv_span);
}
fn local_shadow_depth_fast(k:vec2<f32>,distance:f32)->f32 {
 return max(k.x/distance-k.y,0.);
}
fn local_shadow_distance_fast(k:vec2<f32>,depth:f32)->f32 {
 return k.x/(depth+k.y);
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
// Where a point is looked up in the atlas: its atlas UV, its depth and its
// face's rectangle (local_shadow_bounds).
struct LocalShadowLookup {
 uv:vec2<f32>,
 depth:f32,
 bounds:vec4<f32>,
}
// Where a point is looked up on a cube: its atlas UV, its metres from the
// light along its face's axis, its face's rectangle (local_shadow_bounds),
// and whether the light draws that face; one it does not holds no caster.
struct LocalShadowCubeFace {
 uv:vec2<f32>,
 across:f32,
 bounds:vec4<f32>,
 drawn:bool,
}
// The face of the point `v` from a cube's light reaching `range`, beyond its
// near plane, with `border` in UV (LocalShadowPixel.border). It lies no
// farther than the far plane at the range, as its depth does
// (local_shadow_depth).
fn local_shadow_cube_face(shadow:LocalShadow,range:f32,v:vec3<f32>,border:f32)->LocalShadowCubeFace {
 let uv_slice=cubemap_to_uv(v);
 let face=u32(uv_slice.z);
 let corner=local_shadow_corner(shadow,face);
 let face_uv=vec2(uv_slice.x,1.-uv_slice.y);
 return LocalShadowCubeFace(corner+face_uv*shadow.size,min(uv_slice.w,range),local_shadow_bounds(shadow,corner,border),(shadow.faces&(1u<<face))!=0u);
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
// Perspective local soft-shadow bounds.
//
// The penumbra's expansion above light_radius is capped at
// SOFT_SHADOW_MAX_PENUMBRA_RATIO on the shadowed side (rho >= 0.5) and
// tapers smoothly to 1.0x as blocker coverage rho -> <= 1/8 on the lit
// rim, eliminating both unbounded filter radii from close fixtures and
// k = 1 -> 0 lit-side visibility cliffs (D-162's refinement, 144522b9).
//
// So no filter is wider than the cap times the light's radius at the
// receiver, never below the fixed filter's radius (the filter's reach),
// however near its light a caster lies, and two rules follow from it
// (D-171):
// - Full shadow. Where the pre-check finds the search disc dark, four more
//   hardware taps at the reach, along the rotation's axes, decide it: all
//   dark, the filter returns 0 without its search or its taps. A straight
//   shadow edge the four taps miss lies beyond 0.707 of the reach, where at
//   most 0.09 of the filter's disc is lit; over the pixels' rotations the
//   rule costs under 0.01 of the light, in the penumbra's dark tail from
//   0.71 to 0.98 of the reach, and the mean stays monotonic. A lit sliver
//   narrower than the taps' spacing, beyond the search disc, can be missed.
//   A cube's four taps are looked up each in its own face, as its filter's
//   are, and one in a face not drawn is lit.
// - The fixed filter. A reach within the fixed filter's radius is the
//   fixed filter outright, where the soft filter could only return it or
//   clip it to the pre-check's 0 or 1. Every atlas slot size keeps the
//   soft filter whenever its reach exceeds the fixed filter (D-191), so a
//   light never pops between soft PCSS and hard Castaño '13 shadows when
//   the atlas reallocates its faces across slot sizes.
// Godot b130438 (scene_forward_lights_inc.glsl) and Wicked Engine 4323a33
// (shadowHF.hlsli) run their soft filters whole wherever a light's soft
// shadow is on; both rules are SGL's.
const SOFT_SHADOW_MAX_PENUMBRA_RATIO:f32=2.25;

fn local_soft_penumbra(light_radius:f32,f_eff:f32,blocker_count:f32)->f32 {
 let raw=light_radius*(1.0-f_eff)/max(f_eff,1e-3);
 let rho=blocker_count*(1.0/f32(LOCAL_SOFT_BLOCKER_TAPS));
 let max_ratio=mix(1.0,SOFT_SHADOW_MAX_PENUMBRA_RATIO,smoothstep(0.125,0.5,rho));
 return min(raw,light_radius*max_ratio);
}

// The soft filter on a spot's face for a light of `light_radius` metres,
// along the receiver's plane (`slope`): the blockers within the light's
// radius at the receiver, weighted by receiver-proximity f^2 so contact
// casters dominate over fixtures near the bulb, and Godot's penumbra
// constrained by `local_soft_penumbra`.
fn local_shadow_spot_soft(shadow:LocalShadow,range:f32,lookup:LocalShadowLookup,slope:vec2<f32>,shadow_pixel:ptr<function,LocalShadowPixel>,light_radius:f32)->f32 {
 let depth_k=local_shadow_depth_k(shadow,range);
 let receiver=local_shadow_distance_fast(depth_k,lookup.depth);
 // Atlas UV per metre at the receiver.
 let map_size_f=(*shadow_pixel).map_size;
 let inv_map_size=(*shadow_pixel).inv_map_size;
 let max_texel=(*shadow_pixel).max_texel;
 let uv_per_metre=inv_map_size/(shadow.texel_scale*receiver);
 let search=light_radius*uv_per_metre;
 let fixed=calculate_uv_offset_scale_jimenez_fourteen_sized(map_size_f,SPOT_SHADOW_TEXEL_SIZE,frame.shadow_softness);
 // The widest the filter can be.
 let reach=max(fixed,SOFT_SHADOW_MAX_PENUMBRA_RATIO*search);
 if all(reach<=fixed) {
  return sample_shadow_map_castano_thirteen_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds,map_size_f,inv_map_size);
 }
 let rotation=local_shadow_rotation(shadow_pixel);
 let diagonals=any(reach*map_size_f>vec2(LOCAL_SOFT_DIAGONAL_TEXELS));
 let precheck=shadow_soft_precheck_probes(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,slope,0,lookup.bounds,rotation,search,diagonals);
 if precheck>0.0 {
  return 1.0;
 }
 if precheck<0.0 && shadow_soft_reach_dark(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,slope,0,lookup.bounds,rotation,reach) {
  return 0.0;
 }
 let search_spread=LOCAL_SOFT_BLOCKER_SPREAD*search;
 let scaled_search=mat2x2(rotation[0]*search_spread,rotation[1]*search_spread);
 var weighted_f=0.0;
 var weight_sum=0.0;
 var blocker_count=0.0;
 for(var tap=0u;tap<LOCAL_SOFT_BLOCKER_TAPS;tap++) {
  let offset=scaled_search*vogel_offset(tap);
  let uv=clamp(lookup.uv+offset,lookup.bounds.xy,lookup.bounds.zw);
  let plane_depth=max(lookup.depth,receiver_plane_depth(lookup.depth,slope,uv-lookup.uv));
  let blocker=shadow_blocker_texel_sized(local_shadow_atlas,uv,plane_depth,0,map_size_f,max_texel);
  if blocker.y>0. {
   let tap_receiver=local_shadow_distance_fast(depth_k,plane_depth);
   let blocker_dist=local_shadow_distance_fast(depth_k,blocker.x);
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
 return sample_shadow_map_soft_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,slope,0,lookup.bounds,rotation,fixed,penumbra,map_size_f,inv_map_size);
}
// How far along its face's axis the receiver's plane lies on the ray from a
// cube's light through a point `across` metres along that axis, where the
// plane lies `nearer` the light there, as a share of the receiver's distance
// (below 0, farther): the ray meets it 1 / (1 + nearer) of the way to the
// point, or no farther than the light reaches, where the map holds nothing
// beyond.
fn local_shadow_plane_distance(range:f32,across:f32,nearer:f32)->f32 {
 return across/max(1.+nearer,across/range);
}
// The plane across the direction from a cube's light to a receiver, which
// the soft filter's taps lie in: the receiver from the light, one over its
// squared distance, two unit directions across, and the share of that
// distance by which the receiver's own plane nears the light per metre along
// each (receiver_plane_depth_slope).
struct LocalShadowCubeDisc {
 frag_ls:vec3<f32>,
 inv_frag_len_sq:f32,
 tangent:vec3<f32>,
 bitangent:vec3<f32>,
 slope:vec2<f32>,
}
// The point at `disc` metres in the plane, from the light.
fn local_shadow_cube_disc_point(plane:LocalShadowCubeDisc,disc:vec2<f32>)->vec3<f32> {
 return plane.frag_ls+plane.tangent*disc.x+plane.bitangent*disc.y;
}
// How much nearer the light than the plane across its direction the taps
// that look for blockers are compared at `disc`, as a share of the
// receiver's distance: along the receiver's plane, but no farther from the
// light than the receiver (shadow_plane_blocker, D-124). The tap's ray is
// that far from the light |frag_ls| / |tap| of the way to the tap, and the
// tap lies square to the receiver's ray, so |tap|^2 = |frag_ls|^2 + |disc|^2.
fn local_shadow_cube_blocker_nearer(plane:LocalShadowCubeDisc,disc:vec2<f32>)->f32 {
 return max(dot(plane.slope,disc),sqrt(1.+dot(disc,disc)*plane.inv_frag_len_sq)-1.);
}
// One cube hardware 2x2 PCF tap at `disc`, compared as a blocker's is
// (local_shadow_cube_blocker_nearer); lit in a face not drawn.
fn local_shadow_cube_probe_tap(shadow:LocalShadow,range:f32,plane:LocalShadowCubeDisc,disc:vec2<f32>,border:f32)->f32 {
 let face=local_shadow_cube_face(shadow,range,local_shadow_cube_disc_point(plane,disc),border);
 if !face.drawn {
  return 1.;
 }
 let distance=local_shadow_plane_distance(range,face.across,local_shadow_cube_blocker_nearer(plane,disc));
 return sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,face.uv,local_shadow_depth(shadow,range,distance),0,face.bounds);
}
// shadow_soft_precheck_probes across a cube's search disc of `light_radius`
// metres, each tap in its own face.
fn local_shadow_cube_precheck(shadow:LocalShadow,range:f32,plane:LocalShadowCubeDisc,lookup:LocalShadowLookup,rotation:mat2x2<f32>,light_radius:f32,diagonals:bool,border:f32)->f32 {
 var sum=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds);
 var disc=rotation[0]*(SOFT_SHADOW_OUTER_PROBE*light_radius);
 for(var checked=1u;checked<=SOFT_SHADOW_CARDINAL_PROBES;checked++) {
  if sum>0.0 && sum<f32(checked) {
   return 0.0;
  }
  sum+=local_shadow_cube_probe_tap(shadow,range,plane,disc,border);
  disc=vec2(-disc.y,disc.x);
 }
 if sum>0.0 && sum<5.0 {
  return 0.0;
 }
 let uniform_result=select(-1.0,1.0,sum>0.0);
 if !diagonals {
  return uniform_result;
 }
 var diag=0.0;
 disc=(rotation[0]+rotation[1])*(SOFT_SHADOW_OUTER_DIAG*light_radius);
 for(var tap=0u;tap<SOFT_SHADOW_CARDINAL_PROBES;tap++) {
  diag+=local_shadow_cube_probe_tap(shadow,range,plane,disc,border);
  disc=vec2(-disc.y,disc.x);
 }
 return select(0.0,uniform_result,select(diag<=0.0,diag>=4.0,sum>0.0));
}
// shadow_soft_reach_dark for a cube: whether the four taps `reach` metres
// along the rotation's axes are all dark, each in its own face.
fn local_shadow_cube_reach_dark(shadow:LocalShadow,range:f32,plane:LocalShadowCubeDisc,rotation:mat2x2<f32>,reach:f32,border:f32)->bool {
 var disc=rotation[0]*reach;
 for(var tap=0u;tap<SOFT_SHADOW_CARDINAL_PROBES;tap++) {
  if local_shadow_cube_probe_tap(shadow,range,plane,disc,border)>0.0 {
   return false;
  }
  disc=vec2(-disc.y,disc.x);
 }
 return true;
}
// Exact single-face projection of a cube disc when every tap within `reach`
// stays strictly inside the receiver's own cube face (p0.z - max(|p0.x|,|p0.y|) > 2 * reach),
// eliminating per-tap cubemap_to_uv branching, corner lookup and bounds computation.
struct LocalShadowCubeSingleFace {
 p0:vec3<f32>,
 pt:vec3<f32>,
 pb:vec3<f32>,
 center_uv:vec2<f32>,
 half_size:f32,
 bounds:vec4<f32>,
 depth_k:vec2<f32>,
}
fn local_shadow_cube_project_vec(r:vec3<f32>,face:u32)->vec3<f32> {
 switch face {
  case 0u: { return vec3(-r.z,r.y,r.x); }
  case 1u: { return vec3(r.z,r.y,-r.x); }
  case 2u: { return vec3(r.x,-r.z,r.y); }
  case 3u: { return vec3(r.x,r.z,-r.y); }
  case 4u: { return vec3(r.x,r.y,r.z); }
  default: { return vec3(-r.x,r.y,-r.z); }
 }
}
fn local_shadow_cube_single_tap_uv_across(sf:LocalShadowCubeSingleFace,range:f32,disc:vec2<f32>)->vec3<f32> {
 let p=sf.p0+sf.pt*disc.x+sf.pb*disc.y;
 return vec3(sf.center_uv+p.xy*(sf.half_size/p.z),min(p.z,range));
}
fn local_shadow_cube_single_probe_tap(sf:LocalShadowCubeSingleFace,range:f32,plane:LocalShadowCubeDisc,disc:vec2<f32>)->f32 {
 let uva=local_shadow_cube_single_tap_uv_across(sf,range,disc);
 let distance=local_shadow_plane_distance(range,uva.z,local_shadow_cube_blocker_nearer(plane,disc));
 return sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,uva.xy,local_shadow_depth_fast(sf.depth_k,distance),0,sf.bounds);
}
fn local_shadow_cube_single_soft(shadow:LocalShadow,range:f32,plane:LocalShadowCubeDisc,sf:LocalShadowCubeSingleFace,lookup:LocalShadowLookup,shadow_pixel:LocalShadowPixel,rotation:mat2x2<f32>,light_radius:f32,fixed:f32,reach:f32,metres_per_texel:f32)->f32 {
 let diagonals=reach>LOCAL_SOFT_DIAGONAL_TEXELS*metres_per_texel;
 var precheck=0.0;
 {
  var sum=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,sf.bounds);
  var disc=rotation[0]*(SOFT_SHADOW_OUTER_PROBE*light_radius);
  var mixed=false;
  for(var checked=1u;checked<=SOFT_SHADOW_CARDINAL_PROBES;checked++) {
   if sum>0.0 && sum<f32(checked) {
    mixed=true;
    break;
   }
   sum+=local_shadow_cube_single_probe_tap(sf,range,plane,disc);
   disc=vec2(-disc.y,disc.x);
  }
  if !mixed && !(sum>0.0 && sum<5.0) {
   let uniform_result=select(-1.0,1.0,sum>0.0);
   if !diagonals {
    precheck=uniform_result;
   } else {
    var diag=0.0;
    disc=(rotation[0]+rotation[1])*(SOFT_SHADOW_OUTER_DIAG*light_radius);
    for(var tap=0u;tap<SOFT_SHADOW_CARDINAL_PROBES;tap++) {
     diag+=local_shadow_cube_single_probe_tap(sf,range,plane,disc);
     disc=vec2(-disc.y,disc.x);
    }
    precheck=select(0.0,uniform_result,select(diag<=0.0,diag>=4.0,sum>0.0));
   }
  }
 }
 if precheck>0.0 {
  return 1.0;
 }
 if precheck<0.0 {
  var all_dark=true;
  var disc=rotation[0]*reach;
  for(var tap=0u;tap<SOFT_SHADOW_CARDINAL_PROBES;tap++) {
   if local_shadow_cube_single_probe_tap(sf,range,plane,disc)>0.0 {
    all_dark=false;
    break;
   }
   disc=vec2(-disc.y,disc.x);
  }
  if all_dark {
   return 0.0;
  }
 }
 let search_spread=LOCAL_SOFT_BLOCKER_SPREAD*light_radius;
 let scaled_search=mat2x2(rotation[0]*search_spread,rotation[1]*search_spread);
 var weighted_f=0.0;
 var weight_sum=0.0;
 var blocker_count=0.0;
 for(var tap=0u;tap<LOCAL_SOFT_BLOCKER_TAPS;tap++) {
  let disc=scaled_search*vogel_offset(tap);
  let uva=local_shadow_cube_single_tap_uv_across(sf,range,disc);
  let tap_receiver=local_shadow_plane_distance(range,uva.z,local_shadow_cube_blocker_nearer(plane,disc));
  let blocker=shadow_blocker_texel_sized(local_shadow_atlas,clamp(uva.xy,sf.bounds.xy,sf.bounds.zw),local_shadow_depth_fast(sf.depth_k,tap_receiver),0,shadow_pixel.map_size,shadow_pixel.max_texel);
  if blocker.y>0. {
   let blocker_dist=local_shadow_distance_fast(sf.depth_k,blocker.x);
   let f=clamp(blocker_dist/max(tap_receiver,1e-4),1e-3,1.0);
   let w=f*f;
   weighted_f+=f*w;
   weight_sum+=w;
   blocker_count+=1.0;
  }
 }
 var penumbra=0.;
 if blocker_count>0. {
  let f_eff=weighted_f/weight_sum;
  penumbra=local_soft_penumbra(light_radius,f_eff,blocker_count);
 }
 let radius=soft_shadow_radius(vec2(fixed),vec2(penumbra)).x;
 if radius<=fixed {
  return sample_shadow_map_castano_thirteen_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,sf.bounds,shadow_pixel.map_size,shadow_pixel.inv_map_size);
 }
 let scaled_filter=mat2x2(rotation[0]*radius,rotation[1]*radius);
 let radius_texels=radius/max(metres_per_texel,1e-6);
 var sum=0.;
 if radius_texels>SOFT_SHADOW_WIDE_START_TEXELS {
  let w_wide=smoothstep(SOFT_SHADOW_WIDE_START_TEXELS,SOFT_SHADOW_WIDE_FULL_TEXELS,radius_texels);
  var sum_wide=0.;
  for(var tap=0u;tap<LOCAL_SOFT_PCF_TAPS;tap++) {
   let disc=scaled_filter*vogel_offset(tap);
   let uva=local_shadow_cube_single_tap_uv_across(sf,range,disc);
   let distance=local_shadow_plane_distance(range,uva.z,dot(plane.slope,disc));
   sum+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,uva.xy,local_shadow_depth_fast(sf.depth_k,distance),0,sf.bounds);
   let uva_w=local_shadow_cube_single_tap_uv_across(sf,range,-disc);
   let distance_w=local_shadow_plane_distance(range,uva_w.z,-dot(plane.slope,disc));
   sum_wide+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,uva_w.xy,local_shadow_depth_fast(sf.depth_k,distance_w),0,sf.bounds);
  }
  return (sum+w_wide*sum_wide)/(f32(LOCAL_SOFT_PCF_TAPS)*(1.0+w_wide));
 }
 for(var tap=0u;tap<LOCAL_SOFT_PCF_TAPS;tap++) {
  let disc=scaled_filter*vogel_offset(tap);
  let uva=local_shadow_cube_single_tap_uv_across(sf,range,disc);
  let distance=local_shadow_plane_distance(range,uva.z,dot(plane.slope,disc));
  sum+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,uva.xy,local_shadow_depth_fast(sf.depth_k,distance),0,sf.bounds);
 }
 return sum/f32(LOCAL_SOFT_PCF_TAPS);
}
// The soft filter of a cube for a light of `light_radius` metres, at the
// point `frag_ls` from it that `lookup` looks up, on a receiver with
// `normal`: the spiral turned in the plane across the direction to the
// light (Godot's basis), each tap looked up in its own face and compared
// at the depth of the receiver's plane on its ray. Blockers within the
// light's radius at the receiver give a receiver-proximity f^2-weighted
// penumbra constrained by `local_soft_penumbra`; within the fixed filter's
// radius, or with none, it is the fixed filter.
fn local_shadow_cube_soft(shadow:LocalShadow,range:f32,frag_ls:vec3<f32>,normal:vec3<f32>,lookup:LocalShadowLookup,shadow_pixel:ptr<function,LocalShadowPixel>,light_radius:f32)->f32 {
 let map_size_f=(*shadow_pixel).map_size;
 let inv_map_size=(*shadow_pixel).inv_map_size;
 let max_texel=(*shadow_pixel).max_texel;
 let border=(*shadow_pixel).border;
 // The radii in metres at the receiver, and the widest the filter can be.
 let abs_ls=abs(frag_ls);
 let center_dist=min(max(abs_ls.x,max(abs_ls.y,abs_ls.z)),range);
 let metres_per_texel=shadow.texel_scale*center_dist;
 let metres_per_uv=metres_per_texel*map_size_f.x;
 let fixed=calculate_uv_offset_scale_jimenez_fourteen_sized(map_size_f,SPOT_SHADOW_TEXEL_SIZE,frame.shadow_softness).x*metres_per_uv;
 let reach=max(fixed,SOFT_SHADOW_MAX_PENUMBRA_RATIO*light_radius);
 if reach<=fixed {
  return sample_shadow_map_castano_thirteen_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds,map_size_f,inv_map_size);
 }
 let inv_frag_len_sq=1./dot(frag_ls,frag_ls);
 let inv_frag_len=sqrt(inv_frag_len_sq);
 let direction=frag_ls*inv_frag_len;
 let v0=select(vec3(0.,1.,0.),vec3(0.,0.,1.),abs(direction.z)<.999);
 let tangent=normalize(cross(v0,direction));
 let bitangent=cross(tangent,direction);
 let rotation=local_shadow_rotation(shadow_pixel);
 // The share of the receiver's distance by which its plane nears the light
 // per metre across the direction to it (receiver_plane_depth_slope, in
 // the taps' frame: the two directions across, then toward the light).
 let slope=receiver_plane_depth_slope(vec3(dot(normal,tangent),dot(normal,bitangent),-dot(normal,direction)))*inv_frag_len;
 let plane=LocalShadowCubeDisc(frag_ls,inv_frag_len_sq,tangent,bitangent,slope);
 let depth_k=local_shadow_depth_k(shadow,range);
 // When every tap within `reach` stays strictly inside the centre's own cube
 // face, project directly onto that face without per-tap cubemap_to_uv.
 var center_face=4u+u32(frag_ls.z<=0.);
 var minor_max=max(abs_ls.x,abs_ls.y);
 var major_abs=abs_ls.z;
 if abs_ls.x>abs_ls.y && abs_ls.x>abs_ls.z {
  center_face=u32(frag_ls.x<=0.);
  minor_max=max(abs_ls.y,abs_ls.z);
  major_abs=abs_ls.x;
 } else if abs_ls.y>abs_ls.z {
  center_face=2u+u32(frag_ls.y<=0.);
  minor_max=max(abs_ls.x,abs_ls.z);
  major_abs=abs_ls.y;
 }
 if major_abs-minor_max>2.001*reach {
  let half_size=0.5*shadow.size;
  let sf=LocalShadowCubeSingleFace(
   local_shadow_cube_project_vec(frag_ls,center_face),
   local_shadow_cube_project_vec(tangent,center_face),
   local_shadow_cube_project_vec(bitangent,center_face),
   local_shadow_corner(shadow,center_face)+vec2(half_size),
   half_size,
   lookup.bounds,
   depth_k,
  );
  return local_shadow_cube_single_soft(shadow,range,plane,sf,lookup,*shadow_pixel,rotation,light_radius,fixed,reach,metres_per_texel);
 }
 let precheck=local_shadow_cube_precheck(shadow,range,plane,lookup,rotation,light_radius,reach>LOCAL_SOFT_DIAGONAL_TEXELS*metres_per_texel,border);
 if precheck>0.0 {
  return 1.0;
 }
 if precheck<0.0 && local_shadow_cube_reach_dark(shadow,range,plane,rotation,reach,border) {
  return 0.0;
 }
 // Each blocker's distance from the light over its tap's, along the tap's
 // face's axis, weighted by f^2 so contact casters dominate over close light
 // fixtures; a tap in a face not drawn finds none.
 let search_spread=LOCAL_SOFT_BLOCKER_SPREAD*light_radius;
 let scaled_search=mat2x2(rotation[0]*search_spread,rotation[1]*search_spread);
 var weighted_f=0.0;
 var weight_sum=0.0;
 var blocker_count=0.0;
 for(var tap=0u;tap<LOCAL_SOFT_BLOCKER_TAPS;tap++) {
  let disc=scaled_search*vogel_offset(tap);
  let face=local_shadow_cube_face(shadow,range,local_shadow_cube_disc_point(plane,disc),border);
  if !face.drawn {
   continue;
  }
  let tap_receiver=local_shadow_plane_distance(range,face.across,local_shadow_cube_blocker_nearer(plane,disc));
  let blocker=shadow_blocker_texel_sized(local_shadow_atlas,clamp(face.uv,face.bounds.xy,face.bounds.zw),local_shadow_depth_fast(depth_k,tap_receiver),0,map_size_f,max_texel);
  if blocker.y>0. {
   let blocker_dist=local_shadow_distance_fast(depth_k,blocker.x);
   let f=clamp(blocker_dist/max(tap_receiver,1e-4),1e-3,1.0);
   let w=f*f;
   weighted_f+=f*w;
   weight_sum+=w;
   blocker_count+=1.0;
  }
 }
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
 let radius_texels=radius/max(metres_per_texel,1e-6);
 var sum=0.;
 if radius_texels>SOFT_SHADOW_WIDE_START_TEXELS {
  let w_wide=smoothstep(SOFT_SHADOW_WIDE_START_TEXELS,SOFT_SHADOW_WIDE_FULL_TEXELS,radius_texels);
  var sum_wide=0.;
  for(var tap=0u;tap<LOCAL_SOFT_PCF_TAPS;tap++) {
   let disc=scaled_filter*vogel_offset(tap);
   let s_slope=dot(slope,disc);
   let face=local_shadow_cube_face(shadow,range,local_shadow_cube_disc_point(plane,disc),border);
   if !face.drawn {
    sum+=1.;
   } else {
    let distance=local_shadow_plane_distance(range,face.across,s_slope);
    sum+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,face.uv,local_shadow_depth_fast(depth_k,distance),0,face.bounds);
   }
   let face_w=local_shadow_cube_face(shadow,range,local_shadow_cube_disc_point(plane,-disc),border);
   if !face_w.drawn {
    sum_wide+=1.;
   } else {
    let distance_w=local_shadow_plane_distance(range,face_w.across,-s_slope);
    sum_wide+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,face_w.uv,local_shadow_depth_fast(depth_k,distance_w),0,face_w.bounds);
   }
  }
  return (sum+w_wide*sum_wide)/(f32(LOCAL_SOFT_PCF_TAPS)*(1.0+w_wide));
 }
 for(var tap=0u;tap<LOCAL_SOFT_PCF_TAPS;tap++) {
  let disc=scaled_filter*vogel_offset(tap);
  let face=local_shadow_cube_face(shadow,range,local_shadow_cube_disc_point(plane,disc),border);
  if !face.drawn {
   sum+=1.;
   continue;
  }
  let distance=local_shadow_plane_distance(range,face.across,dot(slope,disc));
  sum+=sample_shadow_map_hardware(local_shadow_atlas,shadow_sampler,face.uv,local_shadow_depth_fast(depth_k,distance),0,face.bounds);
 }
 return sum/f32(LOCAL_SOFT_PCF_TAPS);
}
// The fraction of scene light `index`, at `light_position`, `light_radius`
// metres in radius and reaching `range`, that reaches `receiver`
// (SHADOW_RECEIVER_*) at `world` with geometry normal `normal` past its
// shadow's casters; 1 for a light without a shadow. The camera's surfaces
// and fog sample the frame's atlas with their pixel's `shadow_pixel` values
// (local_shadow_pixel); probe captures and ray hits sample its static
// layers, where it has them. The camera's soft filter widens to the
// penumbra of any light of nonzero radius whose reach exceeds the fixed
// filter's radius, across all atlas slot sizes (D-191).
fn local_shadow_visibility(index:u32,light_position:vec3<f32>,light_radius:f32,range:f32,world:vec3<f32>,normal:vec3<f32>,shadow_pixel:ptr<function,LocalShadowPixel>,receiver:u32)->f32 {
 if index>=arrayLength(&local_shadows) {
  return 1.;
 }
 let shadow=local_shadows[index];
 // Never turn a missing map into visibility through a blocker. The
 // caller still applies the light's shadow opacity, including in fog.
 if shadow.kind==LOCAL_SHADOW_UNAVAILABLE {
  return 0.;
 }
 if shadow.kind==LOCAL_SHADOW_NONE || (receiver==SHADOW_RECEIVER_CAPTURE && shadow.layers==0u) {
  return 1.;
 }
 let surface_to_light=light_position-world;
 let toward_light=normalize(surface_to_light);
 let shadow_filtering=shadow_filter(receiver);
 let soft_radius=light_radius*frame.shadow_softness;
 let soft=soft_shadows_enabled && shadow_filtering==SHADOW_FILTER_SOFT && soft_radius>0.;
 let border=(*shadow_pixel).border;
 var lookup:LocalShadowLookup;
 if shadow.kind==LOCAL_SHADOW_CUBE || !spot_lights_enabled {
  // The texel size grows with the distance along the face's axis.
  let distance_to_light=max(abs(surface_to_light.x),max(abs(surface_to_light.y),abs(surface_to_light.z)));
  let offset_position=shadow_receiver_offset(world,normal,toward_light,shadow.texel_scale*distance_to_light,SPOT_SHADOW_NORMAL_BIAS,SPOT_SHADOW_DEPTH_BIAS);
  let frag_ls=offset_position-light_position;
  let face=local_shadow_cube_face(shadow,range,frag_ls,border);
  // A receiver inside the near plane has no represented occlusion interval.
  if face.across<=shadow.near || !face.drawn {
   return 1.;
  }
  lookup=LocalShadowLookup(face.uv,local_shadow_depth(shadow,range,face.across),face.bounds);
  if soft {
   return local_shadow_cube_soft(shadow,range,frag_ls,receiver_plane_normal(normal,toward_light),lookup,shadow_pixel,soft_radius);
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
  lookup=LocalShadowLookup(corner+face_uv*shadow.size,max(ndc.z,0.),local_shadow_bounds(shadow,corner,border));
  if soft {
   return local_shadow_spot_soft(shadow,range,lookup,local_shadow_spot_plane_slope(shadow,clip,receiver_plane_normal(normal,toward_light)),shadow_pixel,soft_radius);
  }
 }
 return sample_shadow_map_sized(local_shadow_atlas,shadow_sampler,lookup.uv,lookup.depth,0,lookup.bounds,shadow_filtering,(*shadow_pixel).map_size,(*shadow_pixel).inv_map_size);
}
