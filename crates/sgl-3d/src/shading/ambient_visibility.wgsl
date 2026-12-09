// The frame's ambient visibility word (view/targets.rs
// AMBIENT_VISIBILITY_FORMAT, R32Uint), which the opaque stage's ambient
// occlusion accumulates and source completion and composition read:
// bits 0..15 the visibility, 0 to 1 in unorm16, which the accumulation's
// running mean needs to follow one 8-bit step of its input at its rate;
// bits 16..31 XeGTAO's world-space unit bent normal, octahedral
// (octahedral.wgsl), snorm8 each coordinate, x in bits 16..23, as
// XeGTAO_EncodeVisibilityBentNormal keeps it in 8 bits an axis (D-178).
// A coordinate is never snorm8's -128 (pack4x8snorm writes -127 to 127),
// so 0x80 in x marks none: the sky, a degenerate sum, or `AMBIENT_VISIBILITY_OPEN`
// when a view runs no ambient occlusion.
const AMBIENT_VISIBILITY_NO_BENT:u32=0x800000u;
// The word of full visibility with no bent normal, which a view that ran
// no ambient occlusion binds.
const AMBIENT_VISIBILITY_OPEN:u32=0x80ffffu;
// The bent normal's storage step in octahedral coordinates, which the
// accumulation's least bent normal weight answers to.
const AMBIENT_VISIBILITY_BENT_STEP:f32=1./127.;
// `visibility` and a unit `bent` normal, or none where `bent` is 0.
fn ambient_visibility_encode(visibility:f32,bent:vec3<f32>)->u32 {
 let level=u32(saturate(visibility)*65535.+.5);
 if dot(bent,bent)<=0. {
  return level|AMBIENT_VISIBILITY_NO_BENT;
 }
 return level|(pack4x8snorm(vec4(octahedral_encode(bent),0.,0.))<<16u);
}
// A word's visibility in x and its bent normal in yzw, 0 where none.
fn ambient_visibility_decode(word:u32)->vec4<f32> {
 let visibility=f32(word&0xffffu)/65535.;
 if (word&0xff0000u)==AMBIENT_VISIBILITY_NO_BENT {
  return vec4(visibility,0.,0.,0.);
 }
 return vec4(visibility,octahedral_decode(unpack4x8snorm(word>>16u).xy));
}
