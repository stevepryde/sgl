// Diffuse ramp adapted from three.js 2431a09f46f34c560bc8e44b33be0e567723d5b9
// src/renderers/shaders/ShaderChunk/{gradientmap_pars_fragment,lights_toon_pars_fragment}.glsl.js
// Copyright © 2010-2026 three.js authors, MIT (../stages/post/smaa/LICENSE-three.txt).
// D-251 uses visible cosine, authored width and energy-limited bands and rim.
// One evaluated surface and the shading every view gives it: rasterized
// fragments (main view and probe captures, surface_raster.wgsl) and
// world-space ray hits (surface_ray.wgsl). The builders evaluate materials;
// direct, indirect and emitted light are computed here. Reads the
// lit bindings (bind_lit.wgsl).
// Whether the scene holds any local light (LitConstants::local_lights):
// where it does not, lit shading compiles out the clustered local-light
// loop and skips cluster lookups when decals are also absent.
override local_lights_enabled:bool=true;
// Whether any material in the scene holds anisotropy or a non-unit
// environment scale (LitConstants::anisotropy): where none does,
// anisotropy tangent resolution and the anisotropic GGX branch compile out.
// `clearcoat_enabled` lives in `surface_options.wgsl` so raster material
// sampling shares one owner (AR-2).
override anisotropy_enabled:bool=true;
// Whether the scene holds an iridescent film (LitConstants::films): where
// it does not, surface_f0s compiles its evaluation out.
override films_enabled:bool=true;
// Whether the scene holds a sheen (LitConstants::sheens) and a material
// that passes diffuse light through (LitConstants::diffuse_transmission):
// where it does not, the sheen's layer, or the transmitted lobe with its
// back-side shadows and indirect light, compiles out.
override sheens_enabled:bool=true;
override diffuse_transmission_enabled:bool=true;
// Whether a material of the scene has an occlusion map of its own or a
// specular or specular colour map (LitConstants::occlusion_specular): where
// none does, ray hits (surface_ray.wgsl) compile their sampling out. Raster
// takes them by material, through its occlusion and specular provider, and
// reads no such constant.
override occlusion_specular_maps_enabled:bool=true;
// Whether the pass leaves the dynamic GI cascades' light to reflection
// source completion: the camera's opaque lighting under
// `Effective::deferred_gi` (GeometryPass's `deferred_gi`,
// stages/reflections/source_gi.wgsl). Where source completion can sample
// the cascades (SurfaceIrradiance.deferred), shade_lit returns the surface's
// response to indirect diffuse light (Shaded.deferred), which completion
// multiplies by the light it samples there, so the cascades are sampled
// once a visible pixel and not at every fragment drawn (D-169, D-178).
override deferred_gi_enabled:bool=false;
struct Surface {
 position:vec3<f32>,
 // Unit direction toward the viewer: the camera for a fragment, back along
 // the ray for a hit.
 view:vec3<f32>,
 // A ray's hit's distance from its ray's origin, which the dynamic GI
 // volume's self-shadow bias does not reach past (ddgi_cascade_light). 0
 // for a fragment: its viewer is far.
 viewer:f32,
 // The mapped base normal, which the base lobes follow; the geometry
 // normal: the interpolated vertex normal toward the side shaded, along
 // which a shadow lookup offsets the receiver, never a mapped normal
 // (normal or bump map, the coat's normal map, decals, scrolling layers),
 // so none of them moves a shadow map's lookup; and the coat normal, which
 // the coat follows: its clearcoat normal map's on the base map's frame,
 // else the geometry normal (KHR_materials_clearcoat); without a coat, the
 // base normal, which no lobe then reads, so that a light reaches the
 // surface by its base normal alone (light_faces) and skips one every lobe
 // would clamp to 0. The builders set it so (raster where the material
 // record has no coat either); the G-buffer records the geometry normal
 // there instead (stable_material), for the ray-traced shadow trace.
 // Filament ef1a133 offsets its spot and cascade shadows along this normal,
 // flipped to the side shaded (getWorldGeometricNormalVector(),
 // shading_geometricNormal in shaders/src/surface_shading_parameters.fs and
 // surface_getters.fs); Bevy 9d12036 its point, spot and directional
 // shadows along the geometric normal too, `in.world_normal`
 // (crates/bevy_pbr/src/render/pbr_functions.wesl, apply_pbr_lighting),
 // which it flips only without tangents or a normal map.
 normal:vec3<f32>,
 geometry_normal:vec3<f32>,
 coat_normal:vec3<f32>,
 base:vec4<f32>,
 metallic:f32,
 // The dielectric reflectance at normal incidence
 // (material_dielectric_f0), which metallic mixes toward the base
 // (surface_f0), and at grazing incidence, the specular strength, which it
 // mixes toward 1 (surface_f90).
 dielectric_f0:vec3<f32>,
 specular:f32,
 // Perceptual roughness, already filtered or clamped by the builder.
 roughness:f32,
 coat:f32,
 coat_roughness:f32,
 // Its KHR_materials_iridescence film at the view (surface_film): none
 // until its builder evaluates one.
 film:SurfaceFilm,
 // KHR_materials_sheen's layer over the base (sheen.wgsl): its linear
 // colour, 0 for none, and its perceptual roughness, already filtered or
 // clamped by the builder.
 sheen:vec3<f32>,
 sheen_roughness:f32,
 // KHR_materials_diffuse_transmission: the share of the light the base
 // diffuses that it passes to its other side, 0 for none, and the colour
 // it passes it in (SurfaceReflectance.transmitted).
 diffuse_transmission:f32,
 diffuse_transmission_color:vec3<f32>,
 // Its volume's thickness in world metres (transmission_world_thickness),
 // 0 for a thin wall, and its Beer-Lambert attenuation coefficient per
 // metre (KHR_materials_volume), which a surface that transmits diffuse
 // light takes: its transmitted lobe lies that far behind it along the
 // reversed geometry normal (surface_transmitted_point) and is attenuated
 // over it (SurfaceReflectance.transmitted). Set where it transmits.
 volume_thickness:f32,
 volume_attenuation:vec3<f32>,
 anisotropy:vec4<f32>,
 emission:vec3<f32>,
 environment_scale:f32,
 // The share of ambient light its material lets reach it
 // (material_occlusion; occlusion.wgsl), which also micro-shadows its
 // direct light (occlusion_micro_shadow).
 occlusion:f32,
 // The share of its diffuse light that light transmitted through it from
 // behind replaces (KHR_materials_transmission; transmission.wgsl), which
 // only the camera's blended draw sets: every other view shows no
 // transmissive surface, so it is 0 there.
 transmission:f32,
 unlit:bool,
 // Moving receivers also weigh dormant probes in the dynamic GI cascades.
 moving:bool,
 // Its clearcoat samples a clearcoat normal map, replacing the G-buffer's
 // geometry normal slot with the mapped coat normal.
 coat_normal_mapped:bool,
}
// What the view supplies beyond the surface.
struct ShadeContext {
 // The view's pixel: it seeds the directional shadow filter's rotation.
 pixel:vec2<f32>,
 // The shadow receiver the surface is (SHADOW_RECEIVER_*): the frame's
 // camera sees it, which selects its directional shadow cascade by view
 // depth; a probe capture or world-space ray hit, which selects the first
 // cascade that holds it; or a dynamic GI probe ray's hit, which shade_lit
 // shades for its diffuse light alone and lights with no light of its
 // own: its caller adds the one light it draws (surface_ray.wgsl).
 receiver:u32,
 // Whether shade_lit adds the surface's environment specular
 // (probe_environment). The main view does not: source completion adds it
 // from the G-buffer. Probe captures and ray hits run no source completion,
 // so they add it from what completion uses.
 environment_specular:bool,
 // Whether shade_lit occludes the surface's ambient light and environment
 // specular by its material's occlusion (Surface.occlusion): every view but
 // the camera's opaque surfaces, whose source completion occludes them by
 // the lesser of it and the frame's ambient occlusion (occlusion.wgsl).
 material_occlusion:bool,
 // The lights and decals that reach the surface: the cluster that holds
 // it (clusters.wgsl), looked up once for its decals and its lights.
 clusters:ClusterRange,
 // What the frame's screen-space method returned for the surface's traced
 // lobe, which shade_lit composes in place of that lobe's environment
 // specular: a blended receiver's where it is the surface at its pixel,
 // else untraced_reflection().
 traced:TracedReflection,
 // The surface position's footprint, which selects the level of a spot's
 // cookie (light_cookie): its screen derivatives under the view's mip bias
 // in raster (raster_position_dx), zero at a ray hit, which samples the
 // first level.
 position_dx:vec3<f32>,
 position_dy:vec3<f32>,
}
// A shaded surface's outgoing radiance; the ambient light within it before
// any occlusion, from the environment's diffuse light and the hemisphere
// fill, or dynamic GI in their place: its diffuse share
// (`ambient`), with its sheen's lobe, and the specular multiple scattering
// it carries (`multi`), but not its transmitted lobe's light, which no
// occlusion occludes (surface_transmitted_ambient);
// and the cascades' sky visibility, 1 outside their coverage.
// Source completion occludes the main view's
// ambient light by its visibility, the diffuse share by the visibility's
// multi-bounce on `albedo` (occlusion_diffuse; OCCLUSION_NO_BOUNCE where
// nothing is lit) and the multiple
// scattering by its specular occlusion (occlusion_ambient), and its sky
// specular by a(n) too (shading/gbuffer.wgsl, occlusion.wgsl); every other
// view's radiance holds its ambient light occluded so by its material's
// occlusion alone (ShadeContext.material_occlusion). Where the pass leaves
// the surface's open indirect diffuse light to the opaque stage's resolve
// (`deferred`, deferred_gi_enabled), `color` holds none of it, and
// `ambient` and `multi` hold what its diffuse share and its multiple
// scattering gain for each unit of that light's irradiance / PI, beneath the
// coat and unoccluded: source completion multiplies them by the resolve's
// light and occludes them as it occludes the ambient light it is given, and
// takes the sky visibility from the resolve too.
struct Shaded {
 color:vec3<f32>,
 ambient:vec3<f32>,
 multi:vec3<f32>,
 sky_visibility:f32,
 albedo:f32,
 deferred:bool,
}
// A surface described by its base color and emission alone.
fn unlit_surface(base:vec4<f32>,emission:vec3<f32>)->Surface {
 var s:Surface;
 s.base=base;
 s.emission=emission;
 s.unlit=true;
 return s;
}
fn shade_unlit(s:Surface)->Shaded {
 return Shaded(s.base.rgb+s.emission,vec3(0.),vec3(0.),1.,OCCLUSION_NO_BOUNCE,false);
}
// The environment specular source completion adds at runtime, for views
// without it (probe captures and ray hits): the installed baked probes, then
// the reflection sky (Frame.reflection_yaw and reflection_intensity) beyond
// them. A second capture pass then sees the first pass's probes, as Unity's
// reflection bounces and Frostbite's iterative probe relighting bake
// interreflection; a ray hit ends its path in them, as Unreal's and HDRP's
// ray-traced reflections take reflection probes at the last bounce. The
// probes' and the sky's shares come apart (EnvironmentSpecular), for the
// cascades' sky visibility occludes the sky's alone.
fn probe_environment(world:vec3<f32>,direction:vec3<f32>,rough:f32)->EnvironmentSpecular {
 let rotation=frame.reflection_yaw;
 let strength=frame.reflection_intensity;
 return collection_environment(world,direction,rough,1.,environment_map,environment_sampler,rotation,strength);
}
// A surface's KHR_materials_iridescence film at its view, which its
// builder evaluates once (surface_film): the film's Fresnel at the view's
// N.V (iridescence_fresnel) over the dielectric F0 (its specular strength
// included, as Filament ef1a133's iridescentF0 takes pixel.f0) and over the
// base, evaluated apart, as the Khronos glTF Sample Renderer (0686eb2
// source/Renderer/shaders/pbr.frag 158–159) and three.js r185 (2431a09
// PhysicalLightingModel.js 505–526) evaluate them, each refit to the F0
// whose Schlick curve toward 1, the film's reflectance at grazing
// incidence, passes through it there (iridescence_refit, Filament's
// F_IridescenceToF0), the F90 the film's share of the base lobe takes
// (surface_f90); and the share of diffuse
// light the film over the dielectric leaves, KHR's rgb_mix: 1 less its
// Fresnel's strongest channel (pbr.frag 385). Its strength is 0 where there
// is none, the zero a Surface starts with.
struct SurfaceFilm {
 strength:f32,
 dielectric:vec3<f32>,
 metal:vec3<f32>,
 diffuse:f32,
}
// The film of strength `strength`, IOR `ior` and `thickness` nanometres
// over `surface`, whose normal, view, base, metallic, dielectric F0 and
// specular strength are set. A film of no thickness is none, as the
// Sample Renderer takes it (pbr.frag 161–163). Each film is evaluated only
// where metallic leaves its F0 a share: a full metal reflects nothing of
// the dielectric's, nor diffuses, and a dielectric nothing of the metal's.
fn surface_film(surface:Surface,strength:f32,ior:f32,thickness:f32)->SurfaceFilm {
 if !films_enabled || strength<=0. || thickness<=0. {
  return SurfaceFilm();
 }
 var film=SurfaceFilm(strength,surface.dielectric_f0,surface.base.rgb,1.);
 let nv=specular_nv(surface.normal,surface.view);
 if surface.metallic<1. {
  let dielectric=iridescence_fresnel(1.,ior,surface.dielectric_f0,thickness,nv);
  film.dielectric=iridescence_refit(dielectric,nv);
  film.diffuse=1.-max(dielectric.r,max(dielectric.g,dielectric.b));
 }
 if surface.metallic>0. {
  let metal=iridescence_fresnel(1.,ior,surface.base.rgb,thickness,nv);
  film.metal=iridescence_refit(metal,nv);
 }
 return film;
}
// A surface's reflectance at normal incidence, its dielectric's and its
// metal's, which metallic mixes (surface_f0), each mixed toward its film's
// by the film's strength (Surface.film), as Filament's iridescentF0 mixes
// it; and the film's strength and the diffuse share it leaves.
struct SurfaceF0 {
 dielectric:vec3<f32>,
 metal:vec3<f32>,
 film:f32,
 film_diffuse:f32,
}
fn surface_f0s(surface:Surface)->SurfaceF0 {
 let film=surface.film;
 if film.strength<=0. {
  return SurfaceF0(surface.dielectric_f0,surface.base.rgb,0.,1.);
 }
 return SurfaceF0(mix(surface.dielectric_f0,film.dielectric,film.strength),mix(surface.base.rgb,film.metal,film.strength),film.strength,film.diffuse);
}
// A surface's specular reflectance at normal incidence: its dielectric F0
// mixed toward its base by metallic, as three.js 0.185.1's
// specularColorBlended and KHR_materials_specular's F0, each under its
// film (surface_f0s). The G-buffer records it (geometry.wgsl).
fn surface_f0(surface:Surface)->vec3<f32> {
 let f=surface_f0s(surface);
 return mix(f.dielectric,f.metal,surface.metallic);
}
// A surface's specular reflectance at grazing incidence (F90): its specular
// strength mixed toward 1 by metallic, as KHR_materials_specular defines it
// (dielectric_f90 = specular), Filament ef1a133's specular-factor path
// computes it (shaders/src/surface_shading_lit.fs, pixel.f90) and three.js
// 0.185.1 does (MeshPhysicalNodeMaterial.setupSpecular, specularF90).
// Under a film the dielectric's is mixed toward the film's, 1, by the
// film's strength, as its F0 is mixed toward the film's (surface_f0s): the
// base lobe's Schlick, linear in F0 and F90, is then KHR_materials_
// iridescence's mix of the bare dielectric's Fresnel, KHR_materials_
// specular's weight on it included, and the film's, which reaches 1 at
// grazing incidence whatever that weight (the Khronos glTF Sample
// Renderer's pbr.frag mixes iridescenceFresnel_dielectric in by
// iridescenceFactor alone, specularWeight scaling only the bare
// dielectric's Fresnel), and passes through both at the view. The G-buffer
// records it (geometry.wgsl).
fn surface_f90(surface:Surface)->f32 {
 return mix(mix(surface.specular,1.,surface.film.strength),1.,surface.metallic);
}
// What shade_lit derives once per surface for its direct lights, as
// Filament's PixelParams: the diffuse colour, and the colour of the
// diffuse light it passes to its other side (KHR_materials_diffuse_
// transmission: the base keeps 1 − diffuse_transmission of the light it
// diffuses and passes the rest through in diffuse_transmission_color, the
// specular layer unchanged, README 205–216), the specular reflectance at
// normal incidence, its dielectric's and metal's (surface_f0s) and mixed
// (surface_f0), and at grazing incidence (surface_f90), the DFG
// lookup at the view, the gain that restores the base lobe's multiply
// scattered energy (pbr_multiscatter_gain, from that lookup), the coat's
// Fresnel toward the view, weighted by the coat (pbr_coat_fresnel), which
// also attenuates shade_lit's ambient, environment and emitted light,
// and its sheen's directional albedo at the view with what the sheen leaves
// of the base beneath it (sheen_scaling), 0 and 1 without a sheen.
struct SurfaceReflectance {
 diffuse:vec3<f32>,
 transmitted:vec3<f32>,
 f0s:SurfaceF0,
 f0:vec3<f32>,
 f90:f32,
 view_dfg:vec2<f32>,
 multiscatter:vec3<f32>,
 coat_fresnel:f32,
 sheen_albedo:f32,
 sheen_scaling:f32,
}
// `view_dfg` is the caller's surface_dfg lookup at the surface's N.V, which
// its environment terms also use.
fn surface_reflectance(surface:Surface,view_dfg:vec2<f32>)->SurfaceReflectance {
 let f0s=surface_f0s(surface);
 let f0=mix(f0s.dielectric,f0s.metal,surface.metallic);
 // Transmitted light takes the share of the diffuse lobes its transmission
 // gives it (KHR_materials_transmission; transmission.wgsl), the base's
 // and the transmitted one alike (KHR README 260–288).
 let dielectric=(1.-surface.metallic)*(1.-surface.transmission);
 let diffuse=surface.base.rgb*dielectric*(1.-surface.diffuse_transmission);
 var transmitted=vec3(0.);
 if surface_transmits(surface) {
  transmitted=surface.diffuse_transmission_color*dielectric*surface.diffuse_transmission*surface_volume_transmittance(surface);
 }
 var coat_fresnel=0.;
 if clearcoat_enabled {
  coat_fresnel=pbr_coat_fresnel(surface.coat_normal,surface.view,surface.coat);
 }
 let sheen_albedo=surface_view_sheen_albedo(surface);
 return SurfaceReflectance(diffuse,transmitted,f0s,f0,surface_f90(surface),view_dfg,pbr_multiscatter_gain(f0,view_dfg),coat_fresnel,sheen_albedo,sheen_scaling(surface.sheen,sheen_albedo));
}
// A surface's sheen's directional albedo at its view (surface_sheen_albedo),
// 0 without a sheen, whose table it does not read.
fn surface_view_sheen_albedo(surface:Surface)->f32 {
 if !sheens_enabled || !any(surface.sheen>vec3(0.)) {
  return 0.;
 }
 return surface_sheen_albedo(specular_nv(surface.normal,surface.view),surface.sheen_roughness);
}
// What a surface's sheen leaves of its base at its view (sheen_scaling).
fn surface_sheen_scaling(surface:Surface)->f32 {
 return sheen_scaling(surface.sheen,surface_view_sheen_albedo(surface));
}
// A surface's base lobe as its environment, probes and reflections light
// it: its specular reflectance at normal and grazing incidence, `f0` and
// `f90`, times what its sheen leaves of the base at its view, `base_share`
// (sheen_scaling), as KHR_materials_sheen dims the base's environment
// reflectance (README 160–169) and Filament ef1a133 its indirect specular
// (surface_light_indirect.fs 393–394). It scales the split sum's single
// scattering exactly, so the G-buffer records it (geometry.wgsl) for
// source completion, and shade_lit passes it to the base lobe and its
// occlusion in every other view.
struct SurfaceBaseLobe {
 f0:vec3<f32>,
 f90:f32,
}
fn surface_environment_lobe(f0:vec3<f32>,f90:f32,base_share:f32)->SurfaceBaseLobe {
 return SurfaceBaseLobe(f0*base_share,f90*base_share);
}
// The weights every source of indirect irradiance takes and the
// environment's multiple scattering (pbr_ibl_weights), at the surface's
// dielectric and metal F0 under its film (surface_f0s), as three.js r185
// (2431a09 PhysicalLightingModel.js 769–784) takes the film's: its diffuse
// keeps what the dielectric does not scatter, channel by channel.
// The base's diffuse weight is its colour's that it keeps of the light it
// diffuses (SurfaceReflectance.diffuse).
fn surface_ibl_weights(surface:Surface,reflectance:SurfaceReflectance)->PbrIblWeights {
 let diffuse=surface.base.rgb*(1.-surface.diffuse_transmission);
 return pbr_ibl_weights(diffuse,surface.metallic,reflectance.f0s.dielectric,reflectance.f0s.metal,reflectance.f90,reflectance.view_dfg);
}
// A zero-initialized response is physical. The raster pipeline or the
// visible hit dispatch supplies a constant enabled bit to the light loops.
struct ToonResponse {
 enabled:bool,
 shadow:vec4<f32>,
 rim:vec4<f32>,
}
fn decode_toon(shadow:u32,rim:u32)->ToonResponse {
 return ToonResponse(true,unpack4x8unorm(shadow),unpack4x8unorm(rim));
}
// Three.js's mapped transition at 0.7 corresponds to cosine 0.4.
const TOON_THRESHOLD:f32=0.4;
struct ToonBand {
 cosine:f32,
 visible:f32,
 weight:f32,
}
// Direct diffuse and the first sun's indirect tint share this sample,
// including a fully shadowed sun that contributes no direct light.
fn toon_band(toon:ToonResponse,cosine:f32,visibility:f32)->ToonBand {
 let x=cosine*saturate(visibility);
 let w=TOON_THRESHOLD*toon.shadow.w;
 if w==0. {
  return ToonBand(cosine,x,step(TOON_THRESHOLD,x));
 }
 return ToonBand(cosine,x,smoothstep(TOON_THRESHOLD-w,TOON_THRESHOLD+w,x));
}
fn toon_diffuse(toon:ToonResponse,band:ToonBand,rim:bool,nv:f32)->vec3<f32> {
 let x=band.visible;
 let q=min(vec3(x),TOON_THRESHOLD*mix(0.5*toon.shadow.rgb,vec3(1.),band.weight));
 if rim {
  let f=1.-saturate(nv);
  let f2=f*f;
  return q+(vec3(x)-q)*toon.rim.rgb*(f2*f2*f);
 }
 return q;
}
fn toon_rectangle(toon:ToonResponse,form:vec3<f32>,integral:f32,visibility:f32)->vec3<f32> {
 let area=min(1.,length(form));
 if area<=0. {
  return vec3(0.);
 }
 return area*toon_diffuse(toon,toon_band(toon,saturate(integral/area),visibility),false,0.);
}
// The light one sample brings to a surface, as Filament's
// surfaceShading(PixelParams, Light), its front lobes at the sample's
// visibility, each micro-shadowed by its material's occlusion at its own
// cosine (surface_direct_brdf, surface_rect_light; D-66, D-125), and its
// transmitted lobe, lit from the other side, at its back side's visibility
// alone (LightSample.transmitted_visibility); a rectangle's integrated over
// its face (surface_rect_light, surface_rect_light_transmitted).
fn surface_direct_light(surface:Surface,reflectance:SurfaceReflectance,light:LightSample)->vec3<f32> {
 return surface_visible_light(surface,reflectance,light,ToonResponse(),false).radiance;
}
struct VisibleLight {
 radiance:vec3<f32>,
 band:f32,
}
fn surface_visible_light(surface:Surface,reflectance:SurfaceReflectance,light:LightSample,toon:ToonResponse,first_sun:bool)->VisibleLight {
 // For toon, visibility enters diffuse inside the band and the remaining
 // lobes separately. Physical shading weights the combined BRDF as usual.
 let combined=select(light.visibility,1.,toon.enabled);
 var lit=vec3(0.);
 let front=light.visibility;
 if light.rect!=NO_RECT_LIGHT {
  let rect=lights[light.rect];
  if front>0. {
   lit+=surface_rect_light(surface,reflectance,rect,light.direction,light.specular,toon,front)*combined;
  }
  if light.transmitted_visibility>0. {
   lit+=surface_rect_light_transmitted(surface,reflectance,rect,light.direction,light.specular)*light.transmitted_visibility;
  }
  return VisibleLight(lit*light.radiance,0.);
 }
 var band:ToonBand;
 if toon.enabled {
  band=toon_band(toon,saturate(dot(surface.normal,light.direction)),front);
 }
 if front>0. {
  lit+=surface_direct_brdf(surface,reflectance,light.direction,light.size,light.specular,toon,front,first_sun,band)*combined;
 }
 if light.transmitted_visibility>0. {
  lit+=surface_transmitted_brdf(surface,reflectance,light.direction,light.specular)*light.transmitted_visibility;
 }
 return VisibleLight(lit*light.radiance,band.weight);
}
// surface_direct_light for a diffuse-only light (LightSample.specular 0),
// which lights the base whole: its Lambertian lobe coupled to the specular
// (surface_diffuse_coupling) and micro-shadowed (surface_diffuse_brdf,
// surface_rect_diffuse), and its transmitted lobe, at the visibilities
// surface_direct_light takes. At specular 0 surface_direct_light's
// specular, sheen and coat lobes are all zero and the layers dim nothing,
// so the two agree, the specular lobes left unevaluated here; a dynamic GI
// probe hit takes its lights through this (surface_ray.wgsl's
// probe_hit_light).
fn surface_direct_diffuse(surface:Surface,reflectance:SurfaceReflectance,light:LightSample)->vec3<f32> {
 var lit=vec3(0.);
 let front=light.visibility;
 if light.rect!=NO_RECT_LIGHT {
  let rect=lights[light.rect];
  if front>0. {
   let form=rect_light_form(rect.position-surface.position,rect.half_width,light_rect_half_height(rect));
   lit+=surface_rect_diffuse(surface,reflectance,form,light.direction)*front;
  }
  if light.transmitted_visibility>0. {
   lit+=surface_rect_light_transmitted(surface,reflectance,rect,light.direction,0.)*light.transmitted_visibility;
  }
  return lit*light.radiance;
 }
 if front>0. {
  lit+=surface_diffuse_brdf(surface,reflectance,light.direction,surface_shadowed_cosine(surface,light.direction))*front;
 }
 if light.transmitted_visibility>0. {
  lit+=surface_transmitted_brdf(surface,reflectance,light.direction,0.)*light.transmitted_visibility;
 }
 return lit*light.radiance;
}
// What a light whose specular lobes `specular` scales (LightSample.specular)
// leaves of the base beneath the sheen: the sheen's scaling at the view
// (SurfaceReflectance.sheen_scaling), as Filament ef1a133 scales the base
// for every light (surface_shading_model_standard.fs 146–149), weighted by
// `specular` up to 1 (surface_layer_weight).
fn surface_sheen_dimming(reflectance:SurfaceReflectance,specular:f32)->f32 {
 return 1.-surface_layer_weight(specular)*(1.-reflectance.sheen_scaling);
}
// What a light whose specular lobes `specular` scales leaves of the base
// beneath the coat: one less the coat's Fresnel toward the view
// (SurfaceReflectance.coat_fresnel), as KHR_materials_clearcoat layers it,
// weighted by `specular` up to 1 (surface_layer_weight).
fn surface_coat_dimming(reflectance:SurfaceReflectance,specular:f32)->f32 {
 if !clearcoat_enabled {
  return 1.;
 }
 return 1.-surface_layer_weight(specular)*reflectance.coat_fresnel;
}
// How much of a layer's dimming of the base (the sheen's, the coat's) a
// light whose specular lobes `specular` scales applies: from none for a
// diffuse-only light (0), which lights the base whole, to the physical
// dimming at 1; above 1 the light only brightens the layers' lobes, as
// Godot's light_specular scales specular alone. The base dielectric's
// coupling of its diffuse light to its specular (surface_diffuse_coupling)
// takes no weight: it is the core material's own split between its diffuse
// and specular, over which the KHR extension layers lie, and
// `Light::specular` weights only those layers' dimming.
fn surface_layer_weight(specular:f32)->f32 {
 return clamp(specular,0.,1.);
}
// Whether a surface passes diffuse light to its other side, where the
// pipeline compiles that in (diffuse_transmission_enabled).
fn surface_transmits(surface:Surface)->bool {
 return diffuse_transmission_enabled && surface.diffuse_transmission>0.;
}
// Where a surface that transmits diffuse light takes it on its other side:
// its volume's thickness behind it along the reversed geometry normal, the
// point Bevy 9d12036 places its second Lambertian lobe at
// (pbr_functions.wesl 377–378); the surface's own point for a thin wall.
fn surface_transmitted_point(surface:Surface)->vec3<f32> {
 return surface.position-surface.geometry_normal*surface.volume_thickness;
}
// What the volume of a surface that transmits diffuse light lets through
// to its other side: Beer-Lambert's transmittance over its thickness
// (volumeAttenuation), as the Khronos glTF Sample Renderer 0686eb2
// attenuates its diffuse BTDF over the volume's mean-scaled thickness
// (source/Renderer/shaders/pbr.frag 174–177, 199–201, 341–343), KHR
// leaving the light inside the volume to KHR_materials_volume (README
// 380–381). 1 for a thin wall or an unattenuating volume.
fn surface_volume_transmittance(surface:Surface)->vec3<f32> {
 return volumeAttenuation(surface.volume_thickness,surface.volume_attenuation);
}
// The mirror image of `direction` in the plane of the surface's normal: the
// direction whose half vector with the view a light behind the surface
// couples its transmitted light at, as the Khronos glTF Sample Renderer
// 0686eb2 mirrors a light behind the surface for the dielectric Fresnel of
// its diffuse BTDF (source/Renderer/shaders/pbr.frag 333–338).
fn surface_mirrored(surface:Surface,direction:vec3<f32>)->vec3<f32> {
 return direction-2.*dot(surface.normal,direction)*surface.normal;
}
// The transmitted lobe of a surface that passes diffuse light to its other
// side (KHR_materials_diffuse_transmission), times its cosine, for a light
// toward `light_direction`: a Lambertian of SurfaceReflectance.transmitted
// about the reversed normal (KHR's diffuse_btdf, README 221–237; Bevy
// 9d12036's second Lambertian lobe, pbr_functions.wesl 417–439), beneath
// the dielectric's Fresnel at the mirrored light (surface_mirrored), the
// sheen (surface_sheen_dimming) and the coat (surface_coat_dimming), as the
// base it is part of.
fn surface_transmitted_brdf(surface:Surface,reflectance:SurfaceReflectance,light_direction:vec3<f32>,specular:f32)->vec3<f32> {
 let cosine=clamp(-dot(surface.normal,light_direction),0.,1.);
 let coupling=surface_diffuse_coupling(surface,reflectance,surface_mirrored(surface,light_direction));
 let lobe=reflectance.transmitted/3.14159265359*coupling*cosine;
 return lobe*surface_sheen_dimming(reflectance,specular)*surface_coat_dimming(reflectance,specular);
}
// The share of its diffuse light a dielectric keeps under a light toward
// `direction`: glTF 2.0's dielectric BRDF mixes the Lambertian base under
// the specular layer by the layer's Fresnel at V.H (Appendix B,
// fresnel_mix), as the Khronos glTF Sample Renderer shades each light
// (0686eb2 source/Renderer/shaders/pbr.frag 314, 381), at the dielectric's
// F0 and its F90, the specular strength (KHR_materials_specular); under a
// film, toward the film's share (SurfaceF0.film_diffuse) by its strength,
// as the Sample Renderer mixes rgb_mix in (pbr.frag 385). Filament, Bevy
// and three.js leave diffuse light whole (D-32).
fn surface_diffuse_coupling(surface:Surface,reflectance:SurfaceReflectance,direction:vec3<f32>)->vec3<f32> {
 let h=normalize(surface.view+direction);
 let layer=vec3(1.)-pbr_fresnel_schlick(clamp(dot(surface.view,h),0.,1.),surface.dielectric_f0,surface.specular);
 return mix(layer,vec3(reflectance.f0s.film_diffuse),reflectance.f0s.film);
}
// surface_direct_light's BRDF times the cosine, for a light toward
// `light_direction` of size `size` (LightSample.size): the Lambertian
// diffuse coupled to the specular (surface_diffuse_coupling), the base
// specular lobe (pbr_anisotropic_specular) with its multiple scattering
// (SurfaceReflectance.multiscatter), the sheen over them (sheen.wgsl), and
// the clearcoat lobe, layered over the base as KHR_materials_clearcoat and
// three.js's finish layer it. A sized light's base specular and coat lobes
// take its representative point (pbr_sized_light) and the cosine there;
// its diffuse light and sheen take its centre. `specular` scales the
// specular lobes, base, sheen and coat, as Godot's light_compute applies
// light_specular, and the sheen's and coat's dimming of the base
// (surface_sheen_dimming, surface_coat_dimming); a diffuse-only light (0)
// evaluates none of them and lights the base whole. Each lobe takes the
// micro-shadowing the surface's occlusion casts (occlusion_micro_shadow) at
// the cosine it takes the light at, on its own normal: the diffuse and
// sheen at the centre's, the base specular at its representative point's,
// the coat's on the coat normal (D-66, D-125), so a lobe a light reaches
// is shadowed less as the occlusion nears 1, and whole at 1.
fn surface_direct_brdf(surface:Surface,reflectance:SurfaceReflectance,light_direction:vec3<f32>,size:f32,specular:f32,toon:ToonResponse,visibility:f32,first_sun:bool,band:ToonBand)->vec3<f32> {
 let shadowed_cosine=surface_shadowed_cosine(surface,light_direction);
 var base:vec3<f32>;
 var visible_specular=specular;
 if toon.enabled {
  visible_specular*=visibility;
  let response=toon_diffuse(toon,band,first_sun,dot(surface.normal,surface.view));
  base=surface_diffuse_brdf(surface,reflectance,light_direction,occlusion_micro_shadow(band.cosine,surface.occlusion))*response;
 } else {
  base=surface_diffuse_brdf(surface,reflectance,light_direction,shadowed_cosine);
 }
 if specular>0. {
  var lobe:vec3<f32>;
  var sized:PbrSizedLight;
  if anisotropy_enabled {
   let alphas=pbr_anisotropic_alphas(surface.roughness,surface.anisotropy.w);
   sized=pbr_sized_light(light_direction,size,reflect(-surface.view,surface.normal),surface.view,alphas);
   lobe=pbr_anisotropic_specular(surface.normal,surface.view,sized.direction,sized.alphas,reflectance.f0,reflectance.f90,surface.anisotropy);
  } else {
   let alpha=surface.roughness*surface.roughness;
   sized=pbr_sized_light(light_direction,size,reflect(-surface.view,surface.normal),surface.view,vec2(alpha));
   lobe=pbr_ggx_lobe(surface.normal,surface.view,sized.direction,sized.alphas.y,reflectance.f0,reflectance.f90);
  }
  let lobe_cosine=clamp(dot(surface.normal,sized.direction),0.,1.);
  base+=lobe*reflectance.multiscatter*sized.intensity*lobe_cosine*occlusion_micro_shadow(lobe_cosine,surface.occlusion)*visible_specular;
 }
 if sheens_enabled && any(surface.sheen>vec3(0.)) {
  let sheen=sheen_lobe(surface.sheen,surface.sheen_roughness,surface.normal,surface.view,light_direction);
  base=base*surface_sheen_dimming(reflectance,specular)+sheen*shadowed_cosine*visible_specular;
 }
 if !clearcoat_enabled || surface.coat<=0. {
  return base;
 }
 var coat=vec3(0.);
 if specular>0. {
  let coat_normal=surface.coat_normal;
  let sized=pbr_sized_light(light_direction,size,reflect(-surface.view,coat_normal),surface.view,vec2(surface.coat_roughness*surface.coat_roughness));
  let coat_specular=pbr_ggx_specular(coat_normal,surface.view,sized.direction,surface.coat_roughness,vec3(.04),1.);
  let coat_cosine=clamp(dot(coat_normal,sized.direction),0.,1.);
  coat=surface.coat*coat_specular*sized.intensity*coat_cosine*occlusion_micro_shadow(coat_cosine,surface.occlusion)*visible_specular;
 }
 return base*surface_coat_dimming(reflectance,specular)+coat;
}
// The cosine a light toward `light_direction` lights the base normal at,
// micro-shadowed by the surface's occlusion (occlusion_micro_shadow), which
// the diffuse and sheen lobes take.
fn surface_shadowed_cosine(surface:Surface,light_direction:vec3<f32>)->f32 {
 let cosine=clamp(dot(surface.normal,light_direction),0.,1.);
 return cosine*occlusion_micro_shadow(cosine,surface.occlusion);
}
// The Lambertian lobe of surface_direct_brdf, coupled to the specular
// (surface_diffuse_coupling), at `shadowed_cosine`
// (surface_shadowed_cosine).
fn surface_diffuse_brdf(surface:Surface,reflectance:SurfaceReflectance,light_direction:vec3<f32>,shadowed_cosine:f32)->vec3<f32> {
 return reflectance.diffuse/3.14159265359*surface_diffuse_coupling(surface,reflectance,light_direction)*shadowed_cosine;
}
// One GGX lobe of surface_rect_light about unit normal `n` at perceptual
// roughness `roughness`, `center` and the half extents being the face's
// relative to the surface: the fit's integral over the face, weighted by its
// magnitude and Fresnel for reflectances `f0` and `f90`.
fn surface_rect_specular(n:vec3<f32>,view_direction:vec3<f32>,roughness:f32,f0:vec3<f32>,f90:f32,center:vec3<f32>,half_width:vec3<f32>,half_height:vec3<f32>)->vec3<f32> {
 // Three.js LTC_Uv saturates N.V before sqrt(1-N.V); unit vectors can round above 1.
 let fit=rect_light_fit(roughness,saturate(dot(n,view_direction)));
 return rect_light_specular_weight(fit,f0,f90)*ltc_integrate_quad(rect_light_frame(n,view_direction,center,half_width,half_height),fit.inverse);
}
// What rectangle `rect`'s face brings to a surface per unit of its luminance:
// Bevy 9d12036's rect_light (crates/bevy_pbr/src/render/pbr_lighting.wesl,
// MIT OR Apache-2.0, src/LICENSE-bevy.txt), its lobes layered as
// surface_direct_brdf layers a punctual light's. Lambertian diffuse is the
// face's form factor (rect_light_form, clipped at the base normal's
// horizon), coupled to the specular toward the face's centre,
// `center_direction` (surface_diffuse_coupling); the base GGX lobe and the
// coat's integrate the fit at their roughness and N.V (rect_light.wgsl),
// weighted by its magnitude and Fresnel, the base with its multiple
// scattering as a punctual light's, where Bevy's takes none. `specular`
// scales the base and coat lobes, and a diffuse-only light (0) evaluates
// neither; the coat's Fresnel toward the view takes from the base as
// `specular` weights it (surface_coat_dimming). A
// rectangle neither lights a sheen nor dims the base beneath one, as
// three.js r185's directRectArea (2431a09 PhysicalLightingModel.js
// 637–689) takes none, Filament having no rectangle lights. The base's
// lobes take the micro-shadowing the surface's occlusion casts at the
// cosine the face lights the base normal from on average
// (rect_light_cosine), the coat's at the coat normal's, so a face partly
// above a normal's horizon is shadowed by the part it shows (D-125). A
// specular lobe whose normal's horizon the whole face lies below takes
// nothing of it (rect_light_rises), so its fit is not looked up; the
// diffuse lobe's clipped form factor does not tell: it is 0 for a large
// face whose centre lies well below the horizon though an edge the lobe
// mirrors stands above it.
fn surface_rect_light(surface:Surface,reflectance:SurfaceReflectance,rect:Light,center_direction:vec3<f32>,specular:f32,toon:ToonResponse,visibility:f32)->vec3<f32> {
 let center=rect.position-surface.position;
 let half_height=light_rect_half_height(rect);
 let form=rect_light_form(center,rect.half_width,half_height);
 // The integrated front lobe. Micro-shadowing below takes the base's
 // lobes together.
 let integral=ltc_horizon_clip(form,dot(surface.normal,form));
 var response=vec3(integral);
 var visible_specular=specular;
 if toon.enabled {
  visible_specular*=visibility;
  response=toon_rectangle(toon,form,integral,visibility);
 }
 var base=reflectance.diffuse*surface_diffuse_coupling(surface,reflectance,center_direction)*response;
 if specular>0. && rect_light_rises(center,rect.half_width,half_height,surface.normal) {
  base+=surface_rect_specular(surface.normal,surface.view,surface.roughness,reflectance.f0,reflectance.f90,center,rect.half_width,half_height)*reflectance.multiscatter*visible_specular;
 }
 base*=surface_rect_micro_shadow(surface,form,surface.normal);
 // A diffuse-only light takes nothing for the coat either
 // (surface_coat_dimming).
 if !clearcoat_enabled || surface.coat<=0. || specular<=0. {
  return base;
 }
 base*=surface_coat_dimming(reflectance,specular);
 if !rect_light_rises(center,rect.half_width,half_height,surface.coat_normal) {
  return base;
 }
 let coat=surface.coat*visible_specular*surface_rect_specular(surface.coat_normal,surface.view,surface.coat_roughness,vec3(.04),1.,center,rect.half_width,half_height);
 return base+coat*surface_rect_micro_shadow(surface,form,surface.coat_normal);
}
// The diffuse lobe of surface_rect_light alone, for a face of vector form
// factor `form` (rect_light_form) whose centre lies toward
// `center_direction`, micro-shadowed as surface_rect_light shadows the
// base's lobes.
fn surface_rect_diffuse(surface:Surface,reflectance:SurfaceReflectance,form:vec3<f32>,center_direction:vec3<f32>)->vec3<f32> {
 var base=reflectance.diffuse*surface_diffuse_coupling(surface,reflectance,center_direction)*ltc_horizon_clip(form,dot(surface.normal,form));
 base*=surface_rect_micro_shadow(surface,form,surface.normal);
 return base;
}
// The micro-shadowing a surface's occlusion casts (occlusion_micro_shadow)
// on its lobes about normal `n` under a rectangle of vector form factor
// `form`, at the cosine the face lights `n` from on average
// (rect_light_cosine), which full visibility does not evaluate.
fn surface_rect_micro_shadow(surface:Surface,form:vec3<f32>,n:vec3<f32>)->f32 {
 if surface.occlusion>=1. {
  return 1.;
 }
 return occlusion_micro_shadow(rect_light_cosine(form,n),surface.occlusion);
}
// What rectangle `rect`'s face brings to the transmitted lobe of a surface
// that passes diffuse light to its other side (surface_transmitted_brdf) per
// unit of its luminance: the face's form factor about the reversed normal,
// as Bevy 9d12036 shades its second Lambertian lobe under rect_light
// (pbr_functions.wesl 664–668), clipped from its world-space vector form
// factor (rect_light_form) as the front's diffuse lobe is, with no frame,
// coupled toward the mirrored centre, beneath the coat as a light whose
// specular lobes `specular` scales sees it (surface_coat_dimming).
fn surface_rect_light_transmitted(surface:Surface,reflectance:SurfaceReflectance,rect:Light,center_direction:vec3<f32>,specular:f32)->vec3<f32> {
 let form=rect_light_form(rect.position-surface.position,rect.half_width,light_rect_half_height(rect));
 let coupling=surface_diffuse_coupling(surface,reflectance,surface_mirrored(surface,center_direction));
 return reflectance.transmitted*coupling*ltc_horizon_clip(form,-dot(surface.normal,form))*surface_coat_dimming(reflectance,specular);
}
// Directional light `index` (Frame.directional_lights) as it reaches a
// surface at `position` with `normal`, `coat_normal` and `geometry_normal`
// (Surface), shadowed when it has the frame's shadow cascades. Where both
// normals face farther from it than its disc's radius, no lobe of the
// front takes it, which the ray-traced shadow trace's reach test never
// narrows (traced_visible), its disc included (pbr_sized_light moves its
// direction at most that far), so the front looks up no shadow. A surface that
// `transmits` diffuse light to its other side takes the light behind its
// normal on that side, its shadow looked up from the cascades
// (directional_light_shadow) at its transmitted lobe's point `back`
// (surface_transmitted_point), offset along the reversed geometry normal,
// as Bevy 9d12036 shadows its transmitted lobe (pbr_functions.wesl
// 621–640).
fn directional_light_sample(index:u32,position:vec3<f32>,normal:vec3<f32>,coat_normal:vec3<f32>,geometry_normal:vec3<f32>,context:ShadeContext,transmits:bool,back:vec3<f32>,sun:vec2<f32>)->LightSample {
 let l=normalize(frame.directional_lights[index].direction_to_light);
 let radiance=water_radiance(index,position,frame.directional_lights[index].color*frame.directional_lights[index].illuminance);
 let disc=frame.directional_lights[index].disc_radius;
 var shadow=0.;
 if sun.x>0. && light_faces(normal,coat_normal,l,disc) {
  shadow=sun.x*directional_light_shadow(index,position,geometry_normal,context.pixel,context.receiver,true);
 }
 var transmitted=0.;
 if transmits && sun.y>0. && dot(normal,l)<0. {
  transmitted=sun.y*directional_light_shadow(index,back,-geometry_normal,context.pixel,context.receiver,false);
 }
 return LightSample(l,radiance,shadow,transmitted,1.,NO_RECT_LIGHT,disc);
}
// The share of the dynamic GI volume's last frame a probe hit reflects
// again, so the bounces it carries converge: Wicked's energy_conservation
// (95e357f ddgi_raytraceCS.hlsl 270–275, MIT, src/LICENSE-wicked.txt). The
// volume holds irradiance / PI, the radiance a hit reflects per unit of its
// diffuse colour, so nothing else scales it; df44c3d's further division by
// PI (492–498) dims every bounce by a further PI and is not taken.
const DYNAMIC_GI_BOUNCE:f32=.95;
// Irradiance / PI beneath the coat. grid_indirect combines the cascades,
// runtime light grid and ambient. Probe hits take damped GI with no coat.
struct SurfaceIrradiance {
 light:vec3<f32>,
 sky_visibility:f32,
 deferred:bool,
}
fn surface_irradiance(s:Surface,normal:vec3<f32>,coat_fresnel:f32,probe_hit:bool,deferred:bool,field:vec4<f32>)->SurfaceIrradiance {
 // Moving receivers weigh dormant probes. A mapped coat replaces the
 // geometry normal in the G-buffer. Both need their own sample here.
 if deferred && !s.moving && (!clearcoat_enabled || !s.coat_normal_mapped) {
  return SurfaceIrradiance(vec3(0.),1.,true);
 }
 var sky=vec4(normal,1.);
 if !probe_hit && dot(normal,s.normal)>=0. {
  sky=specular_dominant_sky_direction(normal,s.coat_normal,s.geometry_normal,s.view,s.roughness,select(0.,s.coat,clearcoat_enabled),s.coat_roughness,select(vec4(0.),s.anisotropy,anisotropy_enabled));
 }
 let gi=dynamic_gi_irradiance_sky(s.position,s.geometry_normal,normal,sky.xyz,sky.w,s.view,s.viewer,probe_hit,s.moving);
 let under_coat=select(1.,select(1.-coat_fresnel,1.,probe_hit),clearcoat_enabled);
 let bounce=select(1.,DYNAMIC_GI_BOUNCE,probe_hit);
 let indirect=grid_indirect(field,normal,select(1.,s.environment_scale,anisotropy_enabled),gi,bounce);
 let sky_visibility=indirect.a;
 var light=indirect.rgb*under_coat;
 if !probe_hit && (view.flags&VIEW_PROBE_CAPTURE)==0u {
  light+=frame_ambient_floor(s.position,view.eye,normal,sky_visibility)*under_coat;
 }
 return SurfaceIrradiance(light,sky_visibility,false);
}
// The indirect light a surface's transmitted lobe takes
// (surface_transmitted_brdf): the irradiance on its other side by the same
// determination (surface_irradiance), along the reversed normal, with its
// geometry normal and view reversed, so the cascades sample that side,
// as Bevy 9d12036 lights its second Lambertian lobe by the ambient and
// environment light along -N (pbr_functions.wesl 672–681, 812–813). Weighted
// as the base's diffuse is, by what the dielectric keeps (`kept`,
// PbrIblWeights), in SurfaceReflectance.transmitted, beneath the sheen
// (`base_share`, what it leaves of the base: sheen_scaling). No occlusion
// occludes it, the material's or the frame's, as Bevy lights it unoccluded
// (diffuse occlusion 1), so it lies outside Shaded.ambient. The Khronos
// glTF Sample Renderer 0686eb2 occludes it by the occlusion map with the
// rest of its image-based light (pbr.frag 276–280); SGL3D does not (D-32).
fn surface_transmitted_ambient(s:Surface,reflectance:SurfaceReflectance,kept:vec3<f32>,base_share:f32,probe_hit:bool,point:vec3<f32>,field:vec4<f32>)->vec3<f32> {
 var back=s;
 back.position=point;
 back.geometry_normal=-s.geometry_normal;
 back.view=-s.view;
 // The other side lies outside the pixel that source completion lights.
 let irradiance=surface_irradiance(back,-s.normal,reflectance.coat_fresnel,probe_hit,false,field);
 return s.diffuse_transmission_color*s.diffuse_transmission*surface_volume_transmittance(s)*kept*base_share*irradiance.light;
}
fn surface_view_reflectance(s:Surface)->SurfaceReflectance {
 return surface_reflectance(s,surface_dfg(specular_nv(s.normal,s.view),s.roughness));
}
fn shade_lit(s:Surface,context:ShadeContext)->Shaded {
 return shade_lit_reflecting(s,context,surface_view_reflectance(s));
}
// shade_lit with the surface's reflectance as surface_reflectance derives
// it at its view's DFG lookup, which a caller that shades the surface's
// lights again finds once for both (surface_ray.wgsl's shade_ray_hit).
fn shade_lit_reflecting(s:Surface,context:ShadeContext,reflectance:SurfaceReflectance)->Shaded {
 return shade_visible(s,context,reflectance,ToonResponse());
}
fn shade_visible(s:Surface,context:ShadeContext,reflectance:SurfaceReflectance,toon:ToonResponse)->Shaded {
 let base=s.base;
 let metallic=s.metallic;
 let n=s.normal;
 let coat_n=select(n,s.coat_normal,clearcoat_enabled);
 let rough=s.roughness;
 let coat=select(0.,s.coat,clearcoat_enabled);
 let coat_rough=s.coat_roughness;
 let emission=s.emission;
 let v=s.view;
 let dfg=reflectance.view_dfg;
 let f0=reflectance.f0;
 let probe_hit=context.receiver==SHADOW_RECEIVER_PROBE_HIT;
 // Every source of indirect irradiance lights the surface by one rule
 // (D-32): its irradiance / PI times the environment's diffuse weight and
 // multiple scattering (pbr_ibl_weights), three.js 0.185.1's
 // PhysicalLightingModel.indirect for its environment. The retained cosine
 // convolution, the hemisphere fill over PI and dynamic GI all hold
 // irradiance / PI, so the result needs no further division by PI.
 var ibl=surface_ibl_weights(s,reflectance);
 // Transmitted light takes the share of the diffuse light its transmission
 // gives it, as three.js r185 mixes the total diffuse toward its backdrop
 // (src/nodes/lighting/LightsNode.js 399-405; transmission.wgsl), the
 // light passed through to the surface's other side too.
 ibl.diffuse*=1.-s.transmission;
 ibl.kept*=1.-s.transmission;
 // The sheen (sheen.wgsl) dims the base, its diffuse light and multiple
 // scattering and its environment specular by its scaling
 // at the view, as Filament ef1a133 dims the base's indirect light
 // (surface_light_indirect.fs 393–394), and adds its own lobe, its albedo
 // at the view times the irradiance, as three.js r185 lights it
 // (2431a09 PhysicalLightingModel.js 738–748, 866–871), where Filament
 // takes prefiltered radiance (397–400): every source of indirect
 // irradiance by the one rule (D-32). Ambient occlusion occludes the lobe
 // with the diffuse share, as three.js does (830–832), so by that share's
 // multi-bounce on the diffuse colour (occlusion_diffuse). A probe
 // hit takes diffuse light alone: neither the sheen nor its dimming, and
 // no multiscattered specular.
 let base_share=select(reflectance.sheen_scaling,1.,probe_hit);
 let sheen=s.sheen*select(reflectance.sheen_albedo,0.,probe_hit);
 let multi=select(ibl.multi*base_share,vec3(0.),probe_hit);
 var diffuse=ibl.diffuse*base_share+sheen;
 let reduced_ao=toon.enabled && !context.material_occlusion && toon.rim.w<1.;
 let deferred_candidate=deferred_gi_enabled && !probe_hit && !s.moving && (!clearcoat_enabled || !s.coat_normal_mapped);
 // Grid visibility belongs to the receiver, independent of light direction.
 // Sample once per side for both indirect lighting and every sun. Keeping
 // the grid lookup out of the shadow loop also bounds Metal register pressure.
 let field=grid_sample(s.position,s.geometry_normal);
 let irradiance=surface_irradiance(s,n,reflectance.coat_fresnel,probe_hit,deferred_candidate && !reduced_ao,field);
 // What the material's occlusion lets reach the surface, where this view
 // occludes by it (ShadeContext.material_occlusion).
 let visibility=select(1.,s.occlusion,context.material_occlusion);
 // The diffuse colour occluded diffuse light bounces on between the
 // surfaces that hide it (occlusion_diffuse), Filament's pixel.diffuseColor
 // (ef1a133 shaders/src/surface_shading_lit.fs getCommonPixelParams).
 let albedo=saturate(base.rgb*(1.-metallic));
 var color=vec3(0.);
 if !toon.enabled {
  color=(diffuse+multi)*irradiance.light;
 }
 // The ambient light that ambient occlusion occludes: the environment's and
 // hemisphere fill's, or dynamic GI in their place, its
 // diffuse share and its multiple scattering apart (occlusion_ambient).
 var unsplit_diffuse=diffuse;
 var ambient=diffuse*irradiance.light;
 var unsplit_ambient=ambient;
 var ambient_multi=multi*irradiance.light;
 // The base lobe the environment, probes and reflections light
 // (surface_environment_lobe), whose F0 its occlusion also reads.
 let base_lobe=surface_environment_lobe(f0,reflectance.f90,base_share);
 // A surface that passes diffuse light to its other side takes that side's
 // indirect light too (surface_transmitted_ambient).
 let transmits=surface_transmits(s);
 let back=surface_transmitted_point(s);
 var sun=vec2(grid_sun(field),0.);
 if transmits {
  let other=grid_sample(back,-s.geometry_normal);
  sun.y=grid_sun(other);
  color+=surface_transmitted_ambient(s,reflectance,ibl.kept,base_share,probe_hit,back,other);
 }
 if !probe_hit {
  // The transmitted lobe takes each light's shadow at its own point; the
  // light's direction and fall-off are the surface's.
  let dir_count=select(select(0u,1u,frame.directional_lights[0].illuminance>0.),FRAME_DIRECTIONAL_LIGHTS,frame.directional_lights[1].illuminance>0.);
  var first_sun=true;
  var tint=vec3(1.);
  for (var dir_i=0u;dir_i<dir_count;dir_i++) {
   if frame.directional_lights[dir_i].illuminance>0. {
    let light=directional_light_sample(dir_i,s.position,n,coat_n,s.geometry_normal,context,transmits,back,sun);
    let visible=surface_visible_light(s,reflectance,light,toon,first_sun);
    color+=visible.radiance;
    if toon.enabled && first_sun {
     tint=mix(toon.shadow.rgb,vec3(1.),visible.band);
     first_sun=false;
    }
   }
  }
  if toon.enabled {
   let tinted=ibl.diffuse*base_share*tint;
   diffuse=tinted+sheen;
   unsplit_diffuse=diffuse;
   unsplit_ambient=diffuse*irradiance.light;
   if reduced_ao {
    // Completion occludes only this fraction of the base and all sheen.
    diffuse=tinted*toon.rim.w+sheen;
   }
   ambient=diffuse*irradiance.light;
   color+=(diffuse+multi)*irradiance.light;
  }
  if local_lights_enabled {
   let cluster=context.clusters;
   let end=cluster.first+cluster.lights;
   if cluster.first<end {
    // What the lights' shadow lookups share at this pixel, found once.
    var shadow_pixel=local_shadow_pixel(context.pixel,context.receiver);
    for (var at=cluster.first;at<end;at++) {
     let light=scene_light_sample_at(cluster_item(at),s.position,n,coat_n,s.geometry_normal,context.pixel,context.receiver,transmits,back,0.,context.position_dx,context.position_dy,&shadow_pixel);
     if light.visibility>0. || light.transmitted_visibility>0. {
      color+=surface_visible_light(s,reflectance,light,toon,false).radiance;
     }
    }
   }
  }
 }
 if context.environment_specular {
  let aniso=select(vec4(0.),s.anisotropy,anisotropy_enabled);
  let lobes=specular_lobes(n,coat_n,v,base_lobe.f0,base_lobe.f90,rough,dfg,coat,coat_rough,aniso,lookup_tables,environment_sampler);
  let traced=context.traced;
  for (var lobe=SPECULAR_BASE;lobe<=SPECULAR_COAT;lobe++) {
   if lobe==SPECULAR_COAT && (!clearcoat_enabled || coat<=0.) {
    continue;
   }
   // The material's occlusion occludes the probes' and the sky's shares,
   // the cascades' sky visibility the sky's alone
   // (occlusion_environment).
   let is_coat=clearcoat_enabled && lobe==SPECULAR_COAT;
   let resolved=probe_environment(s.position,lobes[lobe].direction,lobes[lobe].roughness);
   let occluded=occlusion_environment(lobes[lobe],is_coat,resolved.probes,resolved.sky,visibility,irradiance.sky_visibility,base_lobe.f0);
   let environment=occluded*select(1.,s.environment_scale,anisotropy_enabled);
   if lobe==specular_traced_lobe(coat) && specular_traces(lobes[lobe].roughness,traced.cutoff*traced.cutoff) {
    let fade=specular_trace_fade(lobes[lobe].roughness,traced.cutoff,traced.fade);
    color+=specular_traced(lobes[lobe],traced.reflected,fade,environment);
   } else {
    color+=lobes[lobe].response*environment;
   }
  }
 }
 // The coat lies over emission too. KHR_materials_clearcoat, SGL3D's
 // material definition, layers the coat over the base "including emission"
 // and darkens emission by its Fresnel (Khronos glTF 8e69120,
 // KHR_materials_clearcoat/README.md, Clearcoat and Implementation:
 // Emission), as Bevy 9d12036 (pbr_functions.wesl) and Three.js 0.185.1's
 // WebGL meshphysical shader do. Three.js's node path
 // (NodeMaterial.setupLighting), Filament ef1a133 (surface_shading_lit.fs
 // evaluateMaterial) and Godot b130438 (scene_forward_clustered.glsl) add
 // emission after the coat instead. A dynamic GI probe hit, which takes
 // diffuse light alone beneath no layer, takes its emission whole too.
 color+=emission*select(1.-reflectance.coat_fresnel,1.,probe_hit || !clearcoat_enabled);
 if visibility<1. {
  let multi_occlusion=occlusion_multiscatter(specular_nv(n,v),rough,visibility,base_lobe.f0);
  color=occlusion_ambient(color,ambient,ambient_multi,occlusion_diffuse(visibility,albedo),multi_occlusion);
 }
 if irradiance.deferred {
  // The response to the open light completion gives: what `ambient` and
  // `ambient_multi` would hold for each unit of it beneath the coat, as
  // surface_irradiance's `under_coat` takes it. The diffuse colour in that
  // light is the response's, whatever the light's colour.
  let under_coat=select(1.,1.-reflectance.coat_fresnel,clearcoat_enabled);
  return Shaded(color,diffuse*under_coat,multi*under_coat,1.,occlusion_albedo(albedo,diffuse),true);
 }
 // Source completion's occlusion of the ambient diffuse bounces on the one
 // albedo that stands for the diffuse colour in that light.
 let completion_albedo=occlusion_albedo(albedo,select(unsplit_ambient,unsplit_diffuse,reduced_ao && deferred_candidate));
 if reduced_ao {
  // Match completion's packed material visibility, scalar bounce albedo,
  // and luminance-split reconstruction so changing diffuse_ao_strength
  // with screen AO off preserves every channel.
  let encoded_f0=gbuffer_encode_f0(base_lobe.f0,true,s.occlusion);
  let material_vis=gbuffer_occlusion(encoded_f0);
  let bounce=gbuffer_albedo(gbuffer_albedo_code(completion_albedo));
  let full_diffuse=select(unsplit_ambient,unsplit_diffuse,deferred_candidate);
  let full_multi=select(ambient_multi,multi,deferred_candidate);
  let full_split=gbuffer_encode_ambient_split(full_diffuse,full_multi,completion_albedo,irradiance.sky_visibility);
  let part_split=gbuffer_encode_ambient_split(ambient,ambient_multi,completion_albedo,irradiance.sky_visibility);
  let full=gbuffer_ambient(gbuffer_encode_ambient(unsplit_ambient,ambient_multi),full_split);
  let part=gbuffer_ambient(gbuffer_encode_ambient(ambient,ambient_multi),part_split);
  let diff_occ=occlusion_diffuse(material_vis,vec3(bounce));
  let multi_occ=occlusion_multiscatter(specular_nv(n,v),rough,material_vis,encoded_f0.rgb);
  color+=(full.diffuse-part.diffuse)*diff_occ+(full.multi-part.multi)*multi_occ;
 }
 return Shaded(color,ambient,ambient_multi,irradiance.sky_visibility,completion_albedo,false);
}
