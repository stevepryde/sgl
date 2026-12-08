// Ambient occlusion of a receiver's ambient light: the visibility it takes,
// and how that occludes its ambient diffuse, the specular multiple
// scattering its indirect light carries, and each specular lobe's
// environment; and the micro-shadowing its material's occlusion casts on
// its direct light (occlusion_micro_shadow). Emission is not occluded, and
// the frame's ambient occlusion occludes no direct light. Baked light takes
// the material's occlusion alone, in lit shading (surface.wgsl). Occluded
// diffuse light bounces between the surfaces that hide it
// (occlusion_diffuse, D-110).
// Screen-space and world-space hits are visible surfaces and stay
// unoccluded, as in Filament. Source completion occludes the camera's
// opaque surfaces' ambient light (stages/reflections/source.wgsl); lit
// shading (surface.wgsl) every other view's by its material's occlusion
// alone.

// A receiver's visibility: the lesser of its material's occlusion
// (material_occlusion) and the frame's ambient occlusion, as Filament
// ef1a133 takes min(material.ambientOcclusion, ssao) for its diffuse and
// specular ambient occlusion (shaders/src/surface_light_indirect.fs
// evaluateIBL), Bevy 9d12036 for its diffuse
// (crates/bevy_pbr/src/deferred/deferred_lighting.wesl) and Godot b130438
// for its ambient light (scene_forward_clustered.glsl).
fn occlusion_visibility(material:f32,ambient:f32)->f32 {
 return min(material,ambient);
}
// GTAO's multi-bounce: the visibility of light that has also bounced
// between the surfaces that hide it, of albedo `albedo` each channel, never
// less than `visibility` (Jimenez et al. 2016, "Practical Real-Time
// Strategies for Accurate Indirect Occlusion", their cubic fit; Filament
// ef1a133 shaders/src/surface_ambient_occlusion.fs gtaoMultiBounce,
// Apache-2.0, see LICENSE-filament.txt. Modified: translated to WGSL).
fn occlusion_multi_bounce(visibility:f32,albedo:vec3<f32>)->vec3<f32> {
 let a=2.0404*albedo-vec3(.3324);
 let b=-4.7951*albedo+vec3(.6417);
 let c=2.7552*albedo+vec3(.6903);
 return max(vec3(visibility),((visibility*a+b)*visibility+c)*visibility);
}
// Sentinel negative albedo for surfaces without diffuse multi-bounce (e.g.
// unlit surfaces): occluded diffuse light takes visibility alone.
const OCCLUSION_NO_BOUNCE:f32=-1.;
// What a receiver's `visibility` lets through of its diffuse indirect
// light, each channel: the visibility's multi-bounce on its diffuse colour
// `albedo`, as Filament ef1a133 scales its diffuse indirect light
// (surface_light_indirect.fs evaluateIBL 811, multiBounceAO(diffuseAO,
// pixel.diffuseColor, Fd)) and Bevy 9d12036 its diffuse occlusion
// (crates/bevy_pbr/src/deferred/deferred_lighting.wesl, ssao_multibounce
// on the base colour). Modified: never above 1, which the fit passes by
// 1e-4 near full visibility; full visibility occludes nothing, as
// occlusion_environment; and a negative albedo (OCCLUSION_NO_BOUNCE)
// takes the visibility alone.
fn occlusion_diffuse(visibility:f32,albedo:vec3<f32>)->vec3<f32> {
 if visibility>=1. {
  return vec3(1.);
 }
 if albedo.x<0. {
  return vec3(visibility);
 }
 return min(vec3(1.),occlusion_multi_bounce(visibility,albedo));
}
// The one albedo that stands for a surface's diffuse colour `albedo` where
// its ambient diffuse light `diffuse` is occluded after shading (source
// completion, whose G-buffer has one channel for it): the colour's mean by
// that light's luminance, each channel. The multi-bounce is linear in the
// albedo wherever it exceeds the visibility, so the light it lets through
// has the luminance the three channels' own would have; a grey colour, or
// light in one channel, gives the same light exactly. Without light, the
// colour's luminance.
fn occlusion_albedo(albedo:vec3<f32>,diffuse:vec3<f32>)->f32 {
 let light=luminance(max(diffuse,vec3(0.)));
 if light<=0. {
  return saturate(luminance(albedo));
 }
 return saturate(luminance(albedo*max(diffuse,vec3(0.)))/light);
}
// `color` without the share of its ambient light that occlusion hides,
// never negative: of its ambient diffuse `diffuse`, what
// `diffuse_visibility` (occlusion_diffuse) hides, and of the specular
// multiple scattering `multi` its indirect light carries, what
// `multi_occlusion` (occlusion_multiscatter) hides. Lit colour
// holds each as one additive term, so occluding them after shading equals
// occluding them while shading, as Bevy's deferred lighting applies SSAO in
// a screen pass over its G-buffer (9d12036
// crates/bevy_pbr/src/deferred/deferred_lighting.wesl:65-77).
fn occlusion_ambient(color:vec3<f32>,diffuse:vec3<f32>,multi:vec3<f32>,diffuse_visibility:vec3<f32>,multi_occlusion:vec3<f32>)->vec3<f32> {
 return max(vec3(0.),color-(vec3(1.)-diffuse_visibility)*diffuse-(vec3(1.)-multi_occlusion)*multi);
}
// Specular occlusion of a lobe's environment specular by the receiver's
// `visibility` of it, as Filament's desktop default evaluates it (ef1a133
// shaders/src/surface_ambient_occlusion.fs SpecularAO_Lagarde, applied as
// surface_light_indirect.fs evaluateIBL and evaluateClearCoatIBL do;
// Apache-2.0, see LICENSE-filament.txt. Modified: translated to WGSL).
// Lagarde and de Rousiers 2014, "Moving Frostbite to PBR", with GTAO's
// multi-bounce on the base lobe's F0 (occlusion_multi_bounce), for a lobe
// of perceptual `roughness` seen at cosine `nv` to its normal.
fn specular_occlusion(nv:f32,roughness:f32,coat:bool,visibility:f32,f0:vec3<f32>)->vec3<f32> {
 let alpha=roughness*roughness;
 let ao=clamp(pow(nv+visibility,exp2(-16.*alpha-1.))-1.+visibility,0.,1.);
 if coat {
  return vec3(ao);
 }
 return occlusion_multi_bounce(ao,f0);
}
// A lobe's environment specular, its probes' share `probes` and the sky's
// `sky`, occluded (specular_occlusion): the probes' by the receiver's
// `visibility`, the sky's by that times the volumes' sky visibility a(n),
// `sky_visibility` (surface_indirect_diffuse), as
// Frostbite's sky visibility and Unreal's baked sky occlusion occlude their
// sky light and not reflection captures. Full visibility occludes nothing:
// the multi-bounce fit would raise a white metal's by 1e-4.
fn occlusion_environment(lobe:SpecularLobe,coat:bool,probes:vec3<f32>,sky:vec3<f32>,visibility:f32,sky_visibility:f32,f0:vec3<f32>)->vec3<f32> {
 var occlusion=vec3(1.);
 if visibility<1. {
  occlusion=specular_occlusion(lobe.nv,lobe.roughness,coat,visibility,f0);
 }
 var sky_occlusion=occlusion;
 if sky_visibility<1. {
  sky_occlusion=specular_occlusion(lobe.nv,lobe.roughness,coat,visibility*sky_visibility,f0);
 }
 return probes*occlusion+sky*sky_occlusion;
}
// The share of the specular multiple scattering indirect light carries that
// a receiver's `visibility` lets through: its base lobe's specular occlusion
// (specular_occlusion, at cosine `nv` and perceptual `roughness`, on F0
// `f0`), as Filament ef1a133 occludes its energy-compensated specular by
// its specular occlusion and its multi-bounce (surface_light_indirect.fs
// evaluateIBL 758-759, 782-785, 812). Full visibility occludes nothing, as
// occlusion_environment.
fn occlusion_multiscatter(nv:f32,roughness:f32,visibility:f32,f0:vec3<f32>)->vec3<f32> {
 if visibility>=1. {
  return vec3(1.);
 }
 return specular_occlusion(nv,roughness,false,visibility,f0);
}
// The share of a direct light that a surface's material occlusion
// `visibility` lets reach a lobe, at cosine `nl` between that lobe's normal
// and the direction it takes the light from: Filament ef1a133's
// computeMicroShadowing (shaders/src/surface_lighting.fs 86-91; Apache-2.0,
// see LICENSE-filament.txt. Modified: translated to WGSL, full visibility
// returns 1 unevaluated, and visibility below 1 is not clamped to 0.9999,
// so the share tends to 1 as visibility does at every N·L above 0, D-125),
// Chan 2018, "Material Advances in Call of Duty: WWII". A cosine-weighted
// cone of visibility v has cos² of its half-angle 1 − v, so a light
// reaches the surface where N·L exceeds √(1 − v), fading in quadratically
// below that. glTF's occlusion leaves direct light alone; SGL3D departs
// from it as Filament does, for every light (D-66). Below 1, 1 − v in f32
// is at least 2⁻²⁴, so the aperture stays finite.
fn occlusion_micro_shadow(nl:f32,visibility:f32)->f32 {
 if visibility>=1. {
  return 1.;
 }
 let aperture=inverseSqrt(1.-visibility);
 let micro_shadow=saturate(nl*aperture);
 return micro_shadow*micro_shadow;
}
// The direction a receiver of unit `normal` gathers its ambient light from,
// given its texel of the frame's ambient visibility (`.x` visibility, `.yzw`
// XeGTAO's world-space unit bent normal, Jimenez et al. 2016 Algorithm 2;
// view/targets.rs AMBIENT_VISIBILITY_FORMAT): the normal turned toward the
// bent normal as far as the receiver is occluded (SGL3D's own, #1043).
// Exactly `normal` where nothing occludes it (visibility 1, as the stand-in
// target holds), it has no bent normal (0), or that faces away from it.
fn occlusion_bent_normal(texel:vec4<f32>,normal:vec3<f32>)->vec3<f32> {
 let length_sq=dot(texel.yzw,texel.yzw);
 if texel.x>=1. || length_sq<1e-12 {
  return normal;
 }
 let bent=texel.yzw*inverseSqrt(length_sq);
 if dot(bent,normal)<=0. {
  return normal;
 }
 return normalize(mix(normal,bent,1.-texel.x));
}
