// The G-buffer: what the opaque stage records for later stages, and its
// encodings (shading::gbuffer names the target formats).
//
// normal: RG the mapped base normal, BA the coat normal (its clearcoat normal
//  map's, else the geometry normal), both signed [-1, 1] world-space
//  octahedral coordinates.
// material: coat perceptual roughness, base perceptual roughness, coat
//  strength, and the base lobe's reflectance at grazing incidence (F90,
//  surface_f90) as its environment lights it at the camera's view, beneath
//  its sheen (surface_environment_lobe).
// f0: the base lobe's specular reflectance at normal incidence, as F90
//  holds it; in alpha, one 8-bit code:
//  0 where nothing lit was drawn (unlit materials and the clear); on a lit
//  surface, its material's occlusion in 126ths, plus 1, and 127 more where
//  it takes the baked scene lights (takes_baked_lights in
//  baked_lighting.wgsl): 1-127 and 128-254, decoded at the midpoints
//  (gbuffer_lit, gbuffer_takes_baked_lights, gbuffer_occlusion), as Godot
//  b130438 packs a flag beside 7-bit roughness in one 8-bit channel, its
//  halves apart (scene_forward_clustered.glsl, normal_roughness_output_buffer).
// anisotropy: RG the world anisotropy tangent, signed octahedral as normal
//  holds one (0 without anisotropy), B its strength, A the environment
//  scale, a material value the anisotropy pass of a device that cannot
//  write this target with the others also writes (gbuffer_encode_anisotropy).
// motion: current minus previous unjittered UV, +y down, at most two screens
//  along its longer axis in RG (gbuffer_encode_motion). B holds previous minus
//  current view depth for perspective projections; A is 1 when that depth
//  motion is valid, otherwise 0. Geometry supplies it from both clip positions.
// ambient: in rgb, the ambient light within lit colour (Shaded in
//  surface.wgsl) before occlusion, its diffuse share and the specular
//  multiple scattering it carries together; lit colour's alpha holds the
//  multiple scattering's share of it and the albedo its occluded diffuse
//  share bounces on, two codes in one half float (gbuffer_encode_ambient,
//  gbuffer_encode_ambient_split, gbuffer_ambient), which source completion
//  reads before writing alpha 1, and completion takes from lit colour what
//  its occlusion hides (occlusion_ambient). Zero where nothing lit was
//  drawn. In alpha, the volumes' sky visibility a(n) at a lit pixel, each
//  volume's by its share and 1 in the share neither takes, which
//  completion's occlusion of the sky's specular reads. Where a lit pixel
//  left its open indirect diffuse light to the opaque stage's dynamic GI
//  resolve (Shaded.deferred), lit colour's alpha is its split negated
//  (gbuffer_encode_deferred_split), rgb holds its response to that light's
//  irradiance / PI in place of the light, unoccluded, and alpha is unused:
//  completion multiplies the response by the resolve's light, which also
//  holds the sky visibility (gbuffer_deferred_ambient).
// receiver (the Surface contract, specs/sgl3d-architecture.md): where a
//  blended receiver is the surface, RG its traced lobe's normal as `normal`
//  holds one and B that lobe's perceptual roughness. Read only under a
//  receiver, where the surface depth is nearer than the opaque depth.
//
// Octahedral unit-vector encoding from Bevy b56fc29d3016e641754765244b5ba3f9cc504671,
// crates/bevy_pbr/src/render/utils.wgsl (MIT, see LICENSE-bevy.txt).
// Modified: prefixed names, signed coordinates for float storage (no UNORM
// remap), octahedral_decode_signed, clamp in place of saturate.
// Cigolle et al. 2014, "A Survey of Efficient Representations for Independent
// Unit Vectors", https://jcgt.org/published/0003/02/01/paper.pdf.
fn gbuffer_octahedral_encode(v:vec3<f32>)->vec2<f32> {
 let n=v/(abs(v.x)+abs(v.y)+abs(v.z));
 let wrap=(1.-abs(n.yx))*select(vec2(-1.),vec2(1.),n.xy>vec2(0.));
 return select(wrap,n.xy,n.z>=0.);
}
fn gbuffer_octahedral_decode(v:vec2<f32>)->vec3<f32> {
 var n=vec3(v,1.-abs(v.x)-abs(v.y));
 let t=clamp(-n.z,0.,1.);
 n=vec3(n.xy+select(vec2(t),vec2(-t),n.xy>=vec2(0.)),n.z);
 return normalize(n);
}
fn gbuffer_encode_normals(base:vec3<f32>,coat:vec3<f32>)->vec4<f32> {
 return vec4(gbuffer_octahedral_encode(base),gbuffer_octahedral_encode(coat));
}
fn gbuffer_base_normal(packed:vec4<f32>)->vec3<f32> {
 return gbuffer_octahedral_decode(packed.xy);
}
fn gbuffer_coat_normal(packed:vec4<f32>)->vec3<f32> {
 return gbuffer_octahedral_decode(packed.zw);
}
// The normal of the lobe reflections trace (specular_traced_lobe): the
// coat's on a coated receiver, else the base's.
fn gbuffer_reflection_normal(packed:vec4<f32>,coat:f32)->vec3<f32> {
 let coated=specular_traced_lobe(coat)==SPECULAR_COAT;
 return gbuffer_octahedral_decode(select(packed.xy,packed.zw,coated));
}

struct GBufferMaterial {
 coat_roughness:f32,
 roughness:f32,
 coat:f32,
 f90:f32,
}
fn gbuffer_encode_material(coat_roughness:f32,roughness:f32,coat:f32,f90:f32)->vec4<f32> {
 return vec4(coat_roughness,roughness,coat,f90);
}
fn gbuffer_material(packed:vec4<f32>)->GBufferMaterial {
 return GBufferMaterial(packed.x,packed.y,packed.z,packed.w);
}
// A surface's anisotropy, its world tangent and strength as Surface.anisotropy
// holds them, and its environment scale. The tangent, a unit vector where
// the strength is above 0, takes two channels, as the normals do, so the
// environment scale has the fourth.
fn gbuffer_encode_anisotropy(anisotropy:vec4<f32>,environment_scale:f32)->vec4<f32> {
 var tangent=vec2(0.);
 if anisotropy.w>0. {
  tangent=gbuffer_octahedral_encode(anisotropy.xyz);
 }
 return vec4(tangent,anisotropy.w,environment_scale);
}
// The anisotropy `packed` records, its tangent and strength as
// Surface.anisotropy holds them: zero without anisotropy.
fn gbuffer_anisotropy(packed:vec4<f32>)->vec4<f32> {
 if packed.z<=0. {
  return vec4(0.);
 }
 return vec4(gbuffer_octahedral_decode(packed.xy),packed.z);
}
fn gbuffer_environment_scale(packed:vec4<f32>)->f32 {
 return packed.w;
}
// The perceptual roughness of the lobe reflections trace
// (specular_traced_lobe): the coat's on a coated receiver, else the base's.
// Unlit receivers reflect nothing: 1, which no method traces.
fn gbuffer_traced_roughness(material:GBufferMaterial,lit:bool)->f32 {
 let coated=specular_traced_lobe(material.coat)==SPECULAR_COAT;
 var roughness=select(material.roughness,material.coat_roughness,coated);
 if !lit {
  roughness=1.;
 }
 return roughness;
}

// The lobe reflections trace: its normal and perceptual roughness.
struct GBufferTracedLobe {
 normal:vec3<f32>,
 roughness:f32,
}
// The traced lobe of a surface recorded as `normals`, `material` and `f0`.
fn gbuffer_traced_lobe(normals:vec4<f32>,material:vec4<f32>,f0:vec4<f32>)->GBufferTracedLobe {
 let decoded=gbuffer_material(material);
 return GBufferTracedLobe(gbuffer_reflection_normal(normals,decoded.coat),gbuffer_traced_roughness(decoded,gbuffer_lit(f0)));
}
fn gbuffer_encode_receiver(lobe:GBufferTracedLobe)->vec4<f32> {
 return vec4(gbuffer_octahedral_encode(lobe.normal),lobe.roughness,0.);
}
// Whether a pixel is under a receiver: its surface depth is nearer than its
// opaque depth (reversed Z).
fn gbuffer_under_receiver(surface_depth:f32,opaque_depth:f32)->bool {
 return surface_depth>opaque_depth;
}
// The traced lobe of the surface at a pixel: the receiver layer's
// `receiver` under a receiver, else that of the opaque surface the G-buffer
// records.
fn gbuffer_surface_lobe(surface_depth:f32,opaque_depth:f32,receiver:vec4<f32>,normals:vec4<f32>,material:vec4<f32>,f0:vec4<f32>)->GBufferTracedLobe {
 if gbuffer_under_receiver(surface_depth,opaque_depth) {
  return GBufferTracedLobe(gbuffer_octahedral_decode(receiver.xy),receiver.z);
 }
 return gbuffer_traced_lobe(normals,material,f0);
}

// F0 with whether the surface is `lit`, whether it takes the baked scene
// lights (`takes_baked`), which the ray-traced shadow trace reads to cast no
// ray toward a baked light at a receiver that never takes it, and its
// material's `occlusion` (material_occlusion), which source completion
// takes with the frame's ambient occlusion. An unlit surface records 0
// whatever it would take.
const GBUFFER_OCCLUSION_STEPS:f32=126.;
fn gbuffer_encode_f0(f0:vec3<f32>,lit:bool,takes_baked:bool,occlusion:f32)->vec4<f32> {
 var code=0.;
 if lit {
  code=1.+round(saturate(occlusion)*GBUFFER_OCCLUSION_STEPS)+select(0.,127.,takes_baked);
 }
 return vec4(f0,code/255.);
}
fn gbuffer_lit(packed:vec4<f32>)->bool {
 return packed.a*255.>=.5;
}
// Whether a lit surface takes baked scene lights (Light::baked), as the
// lighting pass decides it for the surface's fragment.
fn gbuffer_takes_baked_lights(packed:vec4<f32>)->bool {
 return packed.a*255.>=127.5;
}
// A lit surface's material occlusion, to 1/126.
fn gbuffer_occlusion(packed:vec4<f32>)->f32 {
 let code=round(packed.a*255.);
 let steps=code-select(1.,128.,gbuffer_takes_baked_lights(packed));
 return saturate(steps/GBUFFER_OCCLUSION_STEPS);
}

// The motion of a point from its unjittered clip positions in this frame and
// the last submitted one, for geometry and the sky alike, at most
// GBUFFER_MOTION_LIMIT screens along its longer axis with its direction kept.
// Two screens is off-screen for every temporal consumer, even after the
// reflections' 3x3 vicinity search moves the reprojected position a few
// texels, and finite in the half-float target. A previous position on or
// behind the previous camera's plane (w <= 0) has no place on screen: its
// motion is the limit, away from where its clip position points, as a point
// in front tends to as its w reaches zero. Wicked Engine 4323a33
// (WickedEngine/shaders/visibility_velocityCS.hlsl) likewise writes velocity
// only for a positive previous w, clamped to one screen. The current w must
// be positive, as a rasterized fragment's is; callers handle a point the
// current camera cannot place on screen.
const GBUFFER_MOTION_LIMIT:f32=2.;
fn gbuffer_encode_motion(current_clip:vec4<f32>,previous_clip:vec4<f32>)->vec2<f32> {
 let current=current_clip.xy/current_clip.w*vec2(0.5,-0.5);
 // The motion times the previous w, finite as w reaches zero; at or behind
 // the plane only the previous position's direction remains.
 let previous_w=max(previous_clip.w,0.);
 let scaled=current*previous_w-previous_clip.xy*vec2(0.5,-0.5);
 let longest=max(abs(scaled.x),abs(scaled.y));
 if previous_w>0. && longest<=GBUFFER_MOTION_LIMIT*previous_w {
  return scaled/previous_w;
 }
 // Directly behind the previous camera no direction remains.
 if longest==0. {
  return vec2(GBUFFER_MOTION_LIMIT,0.);
 }
 return scaled/longest*GBUFFER_MOTION_LIMIT;
}

// NRD's 2.5D motion convention: viewZprev = viewZ + motion.z. For
// SGL's perspective projections clip.w is positive view depth. Both clip
// positions already include instance, skin/morph and shader deformation at
// their frame's time, so this follows moving surfaces as well as the camera.
// XY retains the same bounded, unjittered screen motion. Invalid depth motion
// (behind the old camera or outside finite half storage) rejects AO history.
const GBUFFER_DEPTH_MOTION_LIMIT:f32=65504.;
fn gbuffer_encode_velocity(current_clip:vec4<f32>,previous_clip:vec4<f32>)->vec4<f32> {
 let delta=previous_clip.w-current_clip.w;
 let valid=previous_clip.w>0. && abs(delta)<=GBUFFER_DEPTH_MOTION_LIMIT;
 return vec4(gbuffer_encode_motion(current_clip,previous_clip),
  select(0.,delta,valid),select(0.,1.,valid));
}

// The ambient target's texel for a lit pixel whose ambient light holds the
// diffuse share `diffuse` and the specular multiple scattering `multi`, and
// whose volumes' sky visibility is `sky_visibility`.
fn gbuffer_encode_ambient(diffuse:vec3<f32>,multi:vec3<f32>,sky_visibility:f32)->vec4<f32> {
 return vec4(max(diffuse,vec3(0.))+max(multi,vec3(0.)),sky_visibility);
}
// The multiple scattering's share of that ambient light, by luminance: 0
// where it holds none.
fn gbuffer_multiscatter_share(diffuse:vec3<f32>,multi:vec3<f32>)->f32 {
 let total=luminance(max(diffuse,vec3(0.))+max(multi,vec3(0.)));
 if total<=0. {
  return 0.;
 }
 return saturate(luminance(max(multi,vec3(0.)))/total);
}
// Lit colour's alpha at a lit pixel, the split of its ambient light: the
// multiple scattering's share of it, in 255ths, and the albedo its occluded
// diffuse share bounces on (occlusion_albedo), in 118ths, or none for a
// negative albedo (OCCLUSION_NO_BOUNCE, e.g. unlit surfaces). The G-buffer has no other channel
// free, so the two share the alpha's half float as the bits of its code:
// the share in the low 8 and, above it, 4 for no albedo or 5 more than the
// albedo's step. Those are exactly the finite, normal half floats, 0x0400 to
// 0x7bff, each of which a float target stores and loads unchanged; a
// subnormal one a device may flush to zero, and the rest are infinities and
// NaNs.
const GBUFFER_SHARE_STEPS:f32=255.;
const GBUFFER_ALBEDO_STEPS:f32=118.;
const GBUFFER_SPLIT_NO_ALBEDO:u32=4u;
fn gbuffer_encode_ambient_split(diffuse:vec3<f32>,multi:vec3<f32>,albedo:f32)->f32 {
 let share=u32(round(gbuffer_multiscatter_share(diffuse,multi)*GBUFFER_SHARE_STEPS));
 var level=GBUFFER_SPLIT_NO_ALBEDO;
 if albedo>=0. {
  level+=1u+u32(round(saturate(albedo)*GBUFFER_ALBEDO_STEPS));
 }
 return unpack2x16float((level<<8u)|share).x;
}
// A lit pixel's ambient light from its ambient texel `ambient` and its
// `split` (lit colour's alpha, gbuffer_encode_ambient_split): the diffuse
// share and the multiple scattering, each of the light's colour, exact
// where either is none, the sky visibility, and the albedo the diffuse
// share's occlusion bounces on, negative for none.
struct GBufferAmbient {
 diffuse:vec3<f32>,
 multi:vec3<f32>,
 sky_visibility:f32,
 albedo:f32,
}
fn gbuffer_ambient(ambient:vec4<f32>,split:f32)->GBufferAmbient {
 let code=pack2x16float(vec2(split,0.))&0xffffu;
 let level=code>>8u;
 var albedo=-1.;
 if level>GBUFFER_SPLIT_NO_ALBEDO {
  albedo=saturate(f32(level-GBUFFER_SPLIT_NO_ALBEDO-1u)/GBUFFER_ALBEDO_STEPS);
 }
 let light=max(ambient.rgb,vec3(0.));
 let multi=light*(f32(code&0xffu)/GBUFFER_SHARE_STEPS);
 return GBufferAmbient(light-multi,multi,gbuffer_sky_visibility(ambient),albedo);
}
// The volumes' sky visibility a(n) an ambient texel holds.
fn gbuffer_sky_visibility(ambient:vec4<f32>)->f32 {
 return ambient.a;
}
// Lit colour's alpha at a lit pixel that left its open indirect diffuse
// light to the dynamic GI resolve (Shaded.deferred): the split of its
// response (gbuffer_encode_ambient_split) negated, a negative normal half
// float, which no other split is. Its ambient texel holds the response.
fn gbuffer_encode_deferred_split(split:f32)->f32 {
 return -split;
}
// Whether lit colour's alpha `split` names a pixel the resolve lights.
fn gbuffer_deferred(split:f32)->bool {
 return split<0.;
}
// A deferred pixel's ambient light (gbuffer_ambient) from its ambient
// texel `response`, its `split` and the resolve's `light`: irradiance / PI
// in rgb and the sky's visibility in alpha.
fn gbuffer_deferred_ambient(response:vec4<f32>,split:f32,light:vec4<f32>)->GBufferAmbient {
 return gbuffer_ambient(vec4(max(response.rgb,vec3(0.))*max(light.rgb,vec3(0.)),light.a),-split);
}
