// Light transmitted through a surface from behind it
// (KHR_materials_transmission), across its volume (KHR_materials_volume)
// and spread by dispersion (KHR_materials_dispersion): three.js r185's
// getIBLVolumeRefraction and its helpers (src/nodes/functions/
// PhysicalLightingModel.js 29-185; commit 2431a09f, MIT,
// stages/post/smaa/LICENSE-three.txt), after the Khronos glTF Sample Viewer,
// translated to WGSL with upstream's names and order. The frame behind the
// surface comes from the program's transmission provider
// (transmission_frame_held, transmission_frame_size,
// transmission_frame_sample): the transparent stage's mipmapped copy of the
// composed frame on the Extended binding tier (transmission_extended.wgsl),
// none on Basic (transmission_basic.wgsl).
// Changed: the exit point projects through raster's own clip transform,
// jitter included (scene_raster_clip), and to a texture's UV with +Y down,
// as three.js's WebGPU path flips it; Beer-Lambert's coefficient comes
// precomputed and finite in the record (shading::material::
// attenuation_coefficient), and the record's IOR is 0 for an infinite one,
// so no infinity reaches the shader; dispersion clamps each channel's IOR to
// at least 1, as KHR_materials_dispersion advises (Khronos glTF acfcbe65,
// README 135), so a refracted ray never meets total internal reflection,
// whose refract is 0, a NaN once normalised, nor a channel's IOR of 0 the
// record's infinite one; the result carries the share of the light behind the
// surface that its transmission passes, by channel and as their mean
// (TransmittedLight), which the surface's fog and the blend take; and an
// exit point that does not project in front of the eye, or that projects
// onto an opaque surface nearer than the fragment, reads the frame at the
// fragment instead (transmission_coordinates; D-116).

// Whether a blended pipeline compiles transmission in: while the scene holds
// a transmissive material (view::pipelines::PipelineKey), so that blended
// surfaces pay nothing for it otherwise, as films_enabled spares lit
// fragments a film.
override transmission_enabled:bool=true;
// The reciprocal of the record's IOR `ior` (at least 1, or 0), which
// refraction takes: 0 for an infinite one (KHR_materials_ior's 0), whose
// rays leave along -n. The max keeps the branch select does not take finite.
fn transmission_eta(ior:f32)->f32 {
 return select(1./max(ior,1.),0.,ior==0.);
}
fn getVolumeTransmissionRay(n:vec3<f32>,v:vec3<f32>,thickness:f32,ior:f32,modelMatrix:mat4x4<f32>)->vec3<f32> {
 // Direction of refracted light.
 let refractionVector=refract(-v,normalize(n),transmission_eta(ior));
 // Compute rotation-independent scaling of the model matrix
 // (transmission_model_scale, vertex.wgsl).
 let modelScale=transmission_model_scale(modelMatrix);
 // The thickness is specified in local space.
 return normalize(refractionVector)*thickness*modelScale;
}
// Scale roughness with IOR so that an IOR of 1.0 results in no microfacet
// refraction and an IOR of 1.5 results in the default amount of microfacet
// refraction. An infinite IOR takes the default.
fn applyIorToRoughness(roughness:f32,ior:f32)->f32 {
 return roughness*select(clamp(ior*2.-2.,0.,1.),1.,ior==0.);
}
// The frame behind the surface at `fragCoord` (UV), blurred by the level
// its roughness takes.
fn getTransmissionSample(fragCoord:vec2<f32>,roughness:f32,ior:f32)->vec4<f32> {
 let lod=log2(transmission_frame_size().x)*applyIorToRoughness(roughness,ior);
 return transmission_frame_sample(fragCoord,lod);
}
// How much nearer than the fragment, as a share of its view depth, the
// opaque surface the copy holds at the exit point's UV must lie to be in
// front of it: the two depths are rounded apart where that surface meets
// the fragment's own (about 1e-6 of the depth in f32, as
// SCENE_VOLUME_SAME_FACE says of the volume layers), which this clears with
// margin.
const TRANSMISSION_FOREGROUND:f32=1e-4;
// Where the refracted ray leaves the volume at `refractedRayExit`, on the
// frame behind it: its UV, or `fragCoord`, the fragment's own on that
// frame, `viewDepth` metres deep, where the frame holds nothing the ray
// could reach there.
fn transmission_coordinates(refractedRayExit:vec3<f32>,fragCoord:vec2<f32>,viewDepth:f32)->vec2<f32> {
 // Project refracted vector on the framebuffer, while mapping to
 // normalized device coordinates.
 let ndcPos=scene_raster_clip(vec4(refractedRayExit,1.));
 // Changed: an exit point at or behind the eye's plane (a shading normal
 // that faces away from the view, or a thickness that carries the ray
 // past the eye) has no place on the frame: its division by w is
 // infinite, or mirrors it through the frame's centre. The comparison is
 // false of a NaN too.
 if !(ndcPos.w>0.) {
  return fragCoord;
 }
 let refractionCoords=ndcPos.xy/ndcPos.w;
 // Bounded one frame past each edge, beyond which the clamped sampler
 // returns the edge's texels whatever the distance, so a w near 0 leaves
 // no infinity for the filter's weights to make NaN of.
 let exitCoord=clamp(refractionCoords*vec2(.5,-.5)+.5,vec2(-1.),vec2(2.));
 // Changed: the copy holds the nearest opaque surface at each texel, the
 // fragment's own surroundings in front of it included, which light
 // through the fragment never crossed. Where the one at the exit point's
 // texel lies in front of the fragment, the frame behind the fragment is
 // read unrefracted, as Godot b130438 falls back to its screen UV where
 // the depth at its refraction offset is not behind the fragment
 // (scene/resources/material.cpp 1805-1812; it fades over the first metre
 // behind, which would unbend what lies just behind a pane), and at the
 // fragment itself nothing opaque lies in front: the blended draws test
 // the same depth.
 if transmission_frame_depth(exitCoord)<viewDepth*(1.-TRANSMISSION_FOREGROUND) {
  return fragCoord;
 }
 return exitCoord;
}
// What getIBLVolumeRefraction gives: the light transmitted through the
// surface, (1 - F) times the transmittance times the frame's light behind
// it, none where no copy holds the frame; the share of the light behind it
// that it passes by channel, (1 - F) times the transmittance, which the
// surface's fog leaves out of its in-scatter where the copy holds the
// frame; and their mean, which the blend passes unrefracted where none
// does. three.js's opacity takes the mean of the transmittance alone
// (transmittanceFactor); with (1 - F), the share blended through carries
// what the refracted light does.
struct TransmittedLight {
 light:vec3<f32>,
 passed:vec3<f32>,
 share:f32,
}
// Dispersion refracts each colour channel apart: one ray per channel.
const TRANSMISSION_DISPERSION_CHANNELS:i32=3;
fn getIBLVolumeRefraction(n:vec3<f32>,v:vec3<f32>,roughness:f32,diffuseColor:vec3<f32>,specularColor:vec3<f32>,specularF90:f32,position:vec3<f32>,modelMatrix:mat4x4<f32>,ior:f32,thickness:f32,attenuation:vec3<f32>,dispersion:f32,fragCoord:vec2<f32>,viewDepth:f32)->TransmittedLight {
 let held=transmission_frame_held();
 var transmittedLight=vec3(0.);
 var transmittance=vec3(0.);
 if dispersion>0. && ior>0. {
  let halfSpread=(ior-1.)*.025*dispersion;
  let iors=max(vec3(ior-halfSpread,ior,ior+halfSpread),vec3(1.));
  // A ray, sample and transmittance for each channel.
  for (var i=0;i<TRANSMISSION_DISPERSION_CHANNELS;i++) {
   let transmissionRay=getVolumeTransmissionRay(n,v,thickness,iors[i],modelMatrix);
   let refractedRayExit=position+transmissionRay;
   if held {
    // Sample framebuffer to get pixel the refracted ray hits.
    let transmissionSample=getTransmissionSample(transmission_coordinates(refractedRayExit,fragCoord,viewDepth),roughness,iors[i]);
    transmittedLight[i]=transmissionSample[i];
   }
   transmittance[i]=diffuseColor[i]*volumeAttenuation(length(transmissionRay),attenuation)[i];
  }
 } else {
  let transmissionRay=getVolumeTransmissionRay(n,v,thickness,ior,modelMatrix);
  let refractedRayExit=position+transmissionRay;
  if held {
   // Sample framebuffer to get pixel the refracted ray hits.
   transmittedLight=getTransmissionSample(transmission_coordinates(refractedRayExit,fragCoord,viewDepth),roughness,ior).rgb;
  }
  transmittance=diffuseColor*volumeAttenuation(length(transmissionRay),attenuation);
 }
 let attenuatedColor=transmittance*transmittedLight;
 // Get the specular component.
 let F=pbr_split_sum(specularColor,specularF90,surface_dfg(specular_nv(n,v),roughness));
 let passed=(vec3(1.)-F)*transmittance;
 return TransmittedLight((vec3(1.)-F)*attenuatedColor,passed,(passed.r+passed.g+passed.b)/3.);
}
