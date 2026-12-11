// The G-buffer: what the opaque stage records for later stages, and its
// encodings (shading::gbuffer names the target formats).
//
// normal: RG the mapped base normal, BA the coat normal (its clearcoat normal
//  map's, else the geometry normal), both signed [-1, 1] world-space
//  octahedral coordinates.
// material: RG base perceptual roughness and the base lobe's reflectance at
//  grazing incidence (F90, surface_f90) as its environment lights it at the
//  camera's view, beneath its sheen (surface_environment_lobe), in Rg8Unorm
//  (MATERIAL_BASE) while no material in the scene has a clearcoat, and in
//  Rgba8Unorm (MATERIAL_COATED) with coat strength and coat perceptual
//  roughness in BA while one does; when Rg8Unorm is read, B loads 0 and
//  gbuffer_material forces coat_roughness to 0.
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
//  While no material in the scene has anisotropy or a non-unit environment
//  scale, a 1x1 stand-in holding (0, 0, 0, 1) is bound instead and read
//  clamped through gbuffer_load_anisotropy.
// motion: current minus previous unjittered UV, +y down, at most two screens
//  along its longer axis in RG (gbuffer_encode_motion). B holds previous minus
//  current view depth for perspective projections; A is 1 when that depth
//  motion is valid, otherwise 0. Geometry supplies it from both clip positions.
// ambient: in rgb (Rg11b10Ufloat where renderable, else Rgba16Float), the
//  ambient light within lit colour (Shaded in surface.wgsl) before occlusion,
//  its diffuse share and the specular multiple scattering it carries together;
//  lit colour's alpha holds the multiple scattering's share of it, the albedo
//  its occluded diffuse share bounces on and the volumes' sky visibility a(n)
//  at the pixel, three codes in the 30,720 finite normal positive half floats
//  0x0400..=0x7bff (gbuffer_encode_ambient, gbuffer_encode_ambient_split,
//  gbuffer_decode_ambient_split, gbuffer_ambient), which source completion
//  reads before writing alpha 1 and screen-space composition reads for sky
//  specular occlusion, and completion takes from lit colour what its occlusion
//  hides (occlusion_ambient). Zero where nothing lit was drawn. Where a lit
//  pixel left its open indirect diffuse light to source completion
//  (Shaded.deferred), lit colour's alpha is its split negated
//  (gbuffer_encode_deferred_split) and ambient's rgb holds its response to
//  that light's irradiance / PI in place of the light, unoccluded: completion
//  multiplies the response by the light it samples there, which also holds the
//  sky visibility (gbuffer_deferred_ambient).
// receiver (the Surface contract, specs/sgl3d-architecture.md): where a
//  blended receiver is the surface, RG its traced lobe's normal as `normal`
//  holds one and B that lobe's perceptual roughness. Read only under a
//  receiver, where the surface depth is nearer than the opaque depth.
//
// Its normals and tangents are octahedral (octahedral.wgsl).
fn gbuffer_encode_normals(base:vec3<f32>,coat:vec3<f32>)->vec4<f32> {
 return vec4(octahedral_encode(base),octahedral_encode(coat));
}
fn gbuffer_base_normal(packed:vec4<f32>)->vec3<f32> {
 return octahedral_decode(packed.xy);
}
fn gbuffer_coat_normal(packed:vec4<f32>)->vec3<f32> {
 return octahedral_decode(packed.zw);
}
// The normal of the lobe reflections trace (specular_traced_lobe): the
// coat's on a coated receiver, else the base's.
fn gbuffer_reflection_normal(packed:vec4<f32>,coat:f32)->vec3<f32> {
 let coated=specular_traced_lobe(coat)==SPECULAR_COAT;
 return octahedral_decode(select(packed.xy,packed.zw,coated));
}

struct GBufferMaterial {
 coat_roughness:f32,
 roughness:f32,
 coat:f32,
 f90:f32,
}
fn gbuffer_encode_material(coat_roughness:f32,roughness:f32,coat:f32,f90:f32)->vec4<f32> {
 return vec4(roughness,f90,coat,coat_roughness);
}
fn gbuffer_material(packed:vec4<f32>)->GBufferMaterial {
 let coat=packed.z;
 return GBufferMaterial(select(0.,packed.w,coat>0.),packed.x,coat,packed.y);
}
// Loads pixel `p` of the anisotropy target, clamped to its extent so the 1x1
// (0, 0, 0, 1) stand-in bound when no material in the scene has anisotropy or
// a non-unit environment scale reads environment_scale 1 at every pixel.
fn gbuffer_load_anisotropy(tex:texture_2d<f32>,p:vec2<i32>)->vec4<f32> {
 let at=clamp(p,vec2(0),vec2<i32>(textureDimensions(tex))-vec2(1));
 return textureLoad(tex,at,0);
}
// A surface's anisotropy, its world tangent and strength as Surface.anisotropy
// holds them, and its environment scale. The tangent, a unit vector where
// the strength is above 0, takes two channels, as the normals do, so the
// environment scale has the fourth.
fn gbuffer_encode_anisotropy(anisotropy:vec4<f32>,environment_scale:f32)->vec4<f32> {
 var tangent=vec2(0.);
 if anisotropy.w>0. {
  tangent=octahedral_encode(anisotropy.xyz);
 }
 return vec4(tangent,anisotropy.w,environment_scale);
}
// The anisotropy `packed` records, its tangent and strength as
// Surface.anisotropy holds them: zero without anisotropy.
fn gbuffer_anisotropy(packed:vec4<f32>)->vec4<f32> {
 if packed.z<=0. {
  return vec4(0.);
 }
 return vec4(octahedral_decode(packed.xy),packed.z);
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
 return vec4(octahedral_encode(lobe.normal),lobe.roughness,0.);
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
  return GBufferTracedLobe(octahedral_decode(receiver.xy),receiver.z);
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
// diffuse share `diffuse` and the specular multiple scattering `multi`.
fn gbuffer_encode_ambient(diffuse:vec3<f32>,multi:vec3<f32>)->vec4<f32> {
 return vec4(max(diffuse,vec3(0.))+max(multi,vec3(0.)),0.);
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
// Lit colour's alpha at a lit pixel, the split of its ambient light and its
// sky visibility: the multiple scattering's share of it in 23rds (24 steps,
// 0..=23), the albedo its occluded diffuse share bounces on (occlusion_albedo)
// in 18ths (20 states: 0 for a negative albedo such as OCCLUSION_NO_BOUNCE, or
// 1..=19 for 0..=18), and the volumes' sky visibility in 63rds (64 steps,
// 0..=63). 24 * 20 * 64 = 30,720 codes fill the finite, normal positive half
// floats 0x0400..=0x7bff exactly, each stored and loaded unchanged without
// subnormals, infinities or NaNs, and untouched by transparent receivers.
const GBUFFER_SPLIT_BASE:u32=0x0400u;
const GBUFFER_SPLIT_MAX:u32=0x7bffu;
const GBUFFER_SHARE_STATES:u32=24u;
const GBUFFER_SHARE_STEPS:f32=23.;
const GBUFFER_ALBEDO_STATES:u32=20u;
const GBUFFER_ALBEDO_STEPS:f32=18.;
const GBUFFER_SKY_STEPS:f32=63.;
fn gbuffer_encode_ambient_split(diffuse:vec3<f32>,multi:vec3<f32>,albedo:f32,sky_visibility:f32)->f32 {
 let share=u32(round(gbuffer_multiscatter_share(diffuse,multi)*GBUFFER_SHARE_STEPS));
 var albedo_code=0u;
 if albedo>=0. {
  albedo_code=1u+u32(round(saturate(albedo)*GBUFFER_ALBEDO_STEPS));
 }
 let sky=u32(round(saturate(sky_visibility)*GBUFFER_SKY_STEPS));
 let code=GBUFFER_SPLIT_BASE+((sky*GBUFFER_ALBEDO_STATES+albedo_code)*GBUFFER_SHARE_STATES+share);
 return unpack2x16float(code).x;
}
struct GBufferAmbientSplit {
 share:f32,
 albedo:f32,
 sky_visibility:f32,
}
fn gbuffer_decode_ambient_split(split:f32)->GBufferAmbientSplit {
 let code=pack2x16float(vec2(split,0.))&0x7fffu;
 if code<GBUFFER_SPLIT_BASE || code>GBUFFER_SPLIT_MAX {
  return GBufferAmbientSplit(0.,-1.,1.);
 }
 let packed=code-GBUFFER_SPLIT_BASE;
 let share=f32(packed%GBUFFER_SHARE_STATES)/GBUFFER_SHARE_STEPS;
 let rest=packed/GBUFFER_SHARE_STATES;
 let albedo_code=rest%GBUFFER_ALBEDO_STATES;
 var albedo=-1.;
 if albedo_code>0u {
  albedo=f32(albedo_code-1u)/GBUFFER_ALBEDO_STEPS;
 }
 let sky=f32(rest/GBUFFER_ALBEDO_STATES)/GBUFFER_SKY_STEPS;
 return GBufferAmbientSplit(share,albedo,sky);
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
 let decoded=gbuffer_decode_ambient_split(split);
 let light=max(ambient.rgb,vec3(0.));
 let multi=light*decoded.share;
 return GBufferAmbient(light-multi,multi,decoded.sky_visibility,decoded.albedo);
}
// The volumes' sky visibility a(n) a lit pixel's `split` (lit colour's alpha)
// holds.
fn gbuffer_sky_visibility(split:f32)->f32 {
 return gbuffer_decode_ambient_split(split).sky_visibility;
}
// Lit colour's alpha at a lit pixel that left its open indirect diffuse
// light to source completion (Shaded.deferred): the split of its
// response (gbuffer_encode_ambient_split) negated, a negative normal half
// float, which no other split is. Its ambient texel holds the response.
fn gbuffer_encode_deferred_split(split:f32)->f32 {
 return -split;
}
// Whether lit colour's alpha `split` names a pixel completion lights.
fn gbuffer_deferred(split:f32)->bool {
 return split<0.;
}
// A deferred pixel's ambient light (gbuffer_ambient) from its ambient
// texel `response`, its `split` and the resolve's `light`: irradiance / PI
// in rgb and the sky's visibility in alpha.
fn gbuffer_deferred_ambient(response:vec4<f32>,split:f32,light:vec4<f32>)->GBufferAmbient {
 var ambient=gbuffer_ambient(vec4(max(response.rgb,vec3(0.))*max(light.rgb,vec3(0.)),0.),-split);
 ambient.sky_visibility=light.a;
 return ambient;
}
