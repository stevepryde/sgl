// The planar coverage mask (shading/planar_coverage.rs): per render pixel,
// which planar reflector's surface is the surface there (the Surface
// contract), as its place, from 1, among the reflectors the view shows this
// frame, over 255 in the red of an R8 target; 0 where the surface is no
// shown reflector's: another surface, a non-planar receiver over a reflector, the sky.
// The place of the reflector whose surface is the surface at pixel `p` of
// `mask`, 0 for none. A view that shows no reflector lends a single texel
// that holds 0, so the lookup stays within the mask it is given.
fn planar_coverage_place(mask:texture_2d<f32>,p:vec2<i32>)->u32 {
 let last=vec2<i32>(textureDimensions(mask))-vec2(1);
 return u32(textureLoad(mask,min(p,last),0).r*255.+.5);
}
