// Lagarde, Water drop 3b (2013), explicit porosity. Use the wet
// dielectric share for the film and the porous share for absorption.
// Smooth before filtering to preserve subpixel normal variance.
const MATERIAL_WET:bool=true;
fn material_wetness(base:MaterialSurface)->MaterialSurface {
 let film=modifiers.wetness*(1.-base.metallic);
 if film<=0. {
  return base;
 }
 var wet=base;
 wet.base_color=vec4(base.base_color.rgb*(1.-.7*modifiers.porosity*film),base.base_color.a);
 wet.roughness=mix(base.roughness,min(base.roughness,PBR_MIN_PERCEPTUAL_ROUGHNESS),film);
 // Zero encodes infinite IOR. Interpolate its reciprocal in that case.
 wet.ior=mix(base.ior,1.333,film);
 if base.ior==0. {
  wet.ior=1.333/film;
 }
 return wet;
}
