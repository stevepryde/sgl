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
fn specular_ao_lagarde(nv:f32,visibility:f32,roughness:f32)->f32 {
 if visibility>=1. {
  return 1.;
 }
 let alpha=roughness*roughness;
 return clamp(pow(nv+visibility,exp2(-16.*alpha-1.))-1.+visibility,0.,1.);
}
fn specular_occlusion(nv:f32,roughness:f32,coat:bool,visibility:f32,f0:vec3<f32>)->vec3<f32> {
 let ao=specular_ao_lagarde(nv,visibility,roughness);
 if coat {
  return vec3(ao);
 }
 return occlusion_multi_bounce(ao,f0);
}
// Cone-based specular occlusion from a world-space bent-normal cone:
// Filament ef1a133 shaders/src/surface_ambient_occlusion.fs
// sphericalCapsIntersection and SpecularAO_Cones, with acosFastPositive and
// acosFast from shaders/src/common_math.glsl (Lagarde 2014 degree-1 fit;
// Oat and Sander 2007, "Ambient Aperture Lighting"; Jimenez et al. 2016,
// "Practical Real-Time Strategies for Accurate Indirect Occlusion", Section
// 4.2; Apache-2.0, see LICENSE-filament.txt. Modified: translated to WGSL,
// takes perceptual `roughness` and squares to linear `alpha`, clamps cosine
// arguments into [-1, 1] / [0, 1], and early-outs to 1 without 0/0 division
// when `visibility >= 1` or `alpha <= 0.01` where Filament's smooth-metal
// `smoothstep(0.01, 0.09, alpha)` fade already yields 1).
const OCCLUSION_PI:f32=3.14159265359;
fn occlusion_acos_fast_positive(x:f32)->f32 {
 let clamped=clamp(x,0.,1.);
 return (-.1565827*clamped+1.570796)*sqrt(1.-clamped);
}
fn occlusion_acos_fast(x:f32)->f32 {
 let clamped=clamp(x,-1.,1.);
 let y=abs(clamped);
 let p=(-.1565827*y+1.570796)*sqrt(1.-y);
 return select(OCCLUSION_PI-p,p,clamped>=0.);
}
fn occlusion_spherical_caps(cos_cap1:f32,cos_cap2:f32,cos_distance:f32)->f32 {
 let r1=occlusion_acos_fast_positive(cos_cap1);
 let r2=occlusion_acos_fast_positive(cos_cap2);
 let d=occlusion_acos_fast(cos_distance);
 let cap=max(cos_cap1,cos_cap2);
 if min(r1,r2)<=max(r1,r2)-d {
  return 1.-cap;
 }
 if r1+r2<=d {
  return 0.;
 }
 let delta=abs(r1-r2);
 let x=1.-saturate((d-delta)/max(r1+r2-delta,1e-4));
 let area=x*x*(-2.*x+3.);
 return area*(1.-cap);
}
fn specular_ao_cones(bent_normal:vec3<f32>,visibility:f32,roughness:f32,reflected:vec3<f32>)->f32 {
 let alpha=roughness*roughness;
 if visibility>=1. || alpha<=.01 {
  return 1.;
 }
 let cos_av=sqrt(max(1.-visibility,0.));
 let cos_as=exp2(-3.321928*alpha*alpha);
 let cos_b=dot(bent_normal,reflected);
 let ao=clamp(occlusion_spherical_caps(cos_av,cos_as,cos_b)/max(1.-cos_as,1e-6),0.,1.);
 return mix(1.,ao,smoothstep(.01,.09,alpha));
}
// Horizon-calibrated directional cone specular occlusion (SGL3D's own over
// Filament ef1a133's `SpecularAO_Cones` and `SpecularAO_Lagarde`, D-189):
// Filament's full-sphere denominator `1 - cos_as` includes the below-horizon
// half of a grazing reflection cap while the upper-hemisphere visibility cap
// `cos_av` stops at 90 degrees, causing a ~34-45% step jump at `visibility == 1`
// and darkening unbent grazing roads (`v = 0.98`) below 0.2. Calibrating the
// unbent visibility cap radius via the analytic cubic-smoothstep inverse of
// `specular_ao_lagarde` makes unbent cones reproduce `specular_ao_lagarde`
// smoothly up to `visibility == 1` while preserving full directional opening
// and wall occlusion from XeGTAO's bent normal.
fn specular_ao_cones_horizon(nv:f32,bent_normal:vec3<f32>,visibility:f32,roughness:f32,reflected:vec3<f32>)->f32 {
 let alpha=roughness*roughness;
 if visibility>=1. || alpha<=.01 {
  return 1.;
 }
 let v=clamp(visibility,0.,1.);
 let lag=specular_ao_lagarde(nv,v,roughness);
 let alpha_sq=alpha*alpha;
 let cos_av=sqrt(max(1.-v,0.));
 let cos_as=exp2(-3.321928*alpha_sq);
 let one_minus_t=1.-alpha_sq;
 let unbent_num=one_minus_t*nv+alpha_sq;
 let unbent_den_sq=one_minus_t*one_minus_t+alpha_sq*alpha_sq+2.*alpha_sq*one_minus_t*nv;
 let cos_unbent=clamp(unbent_num*inverseSqrt(max(unbent_den_sq,1e-12)),0.,1.);
 let r1=occlusion_acos_fast_positive(cos_av);
 let r2=occlusion_acos_fast_positive(cos_as);
 let r2_safe=max(r2,1e-4);
 let d_unbent=occlusion_acos_fast(cos_unbent);
 let d_bent=occlusion_acos_fast(dot(bent_normal,reflected));
 let ceil_ao=max(lag,min(1.,(1.-cos_av)/max(1.-cos_as,1e-6)));
 let x_lag=.5-sin(asin(clamp(1.-2.*lag,-1.,1.))*(1./3.));
 let r1_eff=max(r1,d_unbent+(2.*x_lag-1.)*r2_safe);
 let x=saturate((r1_eff+r2_safe-d_bent)/(2.*r2_safe));
 let ao=min(x*x*(3.-2.*x),ceil_ao);
 return mix(1.,ao,smoothstep(.01,.09,alpha));
}
fn specular_occlusion_bent(lobe:SpecularLobe,coat:bool,non_directional:f32,ambient_occlusion:vec4<f32>,f0:vec3<f32>)->vec3<f32> {
 let bent_len_sq=dot(ambient_occlusion.yzw,ambient_occlusion.yzw);
 if ambient_occlusion.x<1. && bent_len_sq>1e-12 {
  let bent=ambient_occlusion.yzw*inverseSqrt(bent_len_sq);
  var ao=specular_ao_cones_horizon(lobe.nv,bent,ambient_occlusion.x,lobe.roughness,normalize(lobe.direction));
  if non_directional<1. {
   ao*=specular_ao_lagarde(lobe.nv,non_directional,lobe.roughness);
  }
  if ao>=1. {
   return vec3(1.);
  }
  if coat {
   return vec3(ao);
  }
  return min(vec3(1.),occlusion_multi_bounce(ao,f0));
 }
 let visibility=occlusion_visibility(non_directional,ambient_occlusion.x);
 if visibility>=1. {
  return vec3(1.);
 }
 return specular_occlusion(lobe.nv,lobe.roughness,coat,visibility,f0);
}
// A lobe's environment specular, its probes' share `probes` and the sky's
// `sky`, occluded: when `ambient_occlusion` carries XeGTAO's bent-normal cone
// (`ambient_occlusion.x < 1` and non-zero `.yzw`), screen-space occlusion
// intersects that cone with `lobe` (specular_ao_cones) while non-directional
// `material_visibility` and `sky_visibility` use Lagarde's specular occlusion;
// without a bent normal (ambient occlusion off, probe captures, ray hits and
// blended surfaces), both fall back to `specular_occlusion`. Full visibility
// occludes nothing: the multi-bounce fit would raise a white metal's by 1e-4.
fn occlusion_environment_bent(lobe:SpecularLobe,coat:bool,probes:vec3<f32>,sky:vec3<f32>,material_visibility:f32,ambient_occlusion:vec4<f32>,sky_visibility:f32,f0:vec3<f32>)->vec3<f32> {
 let occlusion=specular_occlusion_bent(lobe,coat,material_visibility,ambient_occlusion,f0);
 var sky_occlusion=occlusion;
 if sky_visibility<1. {
  sky_occlusion=specular_occlusion_bent(lobe,coat,material_visibility*sky_visibility,ambient_occlusion,f0);
 }
 return probes*occlusion+sky*sky_occlusion;
}
fn occlusion_environment(lobe:SpecularLobe,coat:bool,probes:vec3<f32>,sky:vec3<f32>,visibility:f32,sky_visibility:f32,f0:vec3<f32>)->vec3<f32> {
 return occlusion_environment_bent(lobe,coat,probes,sky,visibility,vec4(1.,0.,0.,0.),sky_visibility,f0);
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
// given its texel of the frame's ambient visibility as
// ambient_visibility_decode gives it (`.x` visibility, `.yzw` XeGTAO's
// world-space unit bent normal, Jimenez et al. 2016 Algorithm 2): the
// normal turned toward the bent normal as far as the receiver is occluded
// (SGL3D's own, #1043).
// Exactly `normal` where nothing occludes it (visibility 1, as the stand-in
// word holds), it has no bent normal (0), or that faces away from it.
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
