// The output's deband dither and transfer, which every pass that writes
// the output shares: the tone map's final passes (tone_map.wgsl) and SMAA's
// blend where it is the last pass (smaa/smaa.wgsl).
//
// Ports Bevy 9d12036's DebandDither::Enabled
// (crates/bevy_core_pipeline/src/tonemapping.wesl screen_space_dither, after
// Vlachos 2015, "Advanced VR Rendering", slide 49, and its use in
// tonemapping/tonemapping_frag.wesl), MIT OR Apache-2.0
// (src/LICENSE-bevy.txt). Changes: it dithers the output, not the
// tone-mapped target, so diagnostics capture the undithered scene and the
// copy from it dithers as the direct path does; and in the exact sRGB
// encoding, not a 2.2 power (D-117), which for an attachment that encodes
// sRGB itself is linear colour stepped by the encoding's own slope
// (srgb_step, D-175).

// Bevy's screen_space_dither: up to half an 8-bit step either way per
// channel, from the output pixel's position.
fn screen_space_dither(frag_coord:vec2<f32>)->vec3<f32> {
 var dither=vec3(dot(vec2(171.,231.),frag_coord));
 dither=fract(dither/vec3(103.,71.,97.));
 return (dither-.5)/255.;
}
// Whether the output stores what is written, so its colour is written
// sRGB-encoded (post::Output): a pipeline constant of the
// pipelines that write the output.
override OUTPUT_ENCODES_SRGB:bool=false;
// How far linear `color` moves per unit of its sRGB encoding: the
// derivative of the sRGB transfer function's decode (IEC 61966-2-1) at it,
// 1 / 12.92 in the linear toe and (2.4 / 1.055) c^(1.4 / 2.4) above, since
// the encoding there is 1.055 c^(1 / 2.4) - 0.055.
fn srgb_step(color:vec3<f32>)->vec3<f32> {
 return select(vec3(2.4/1.055)*pow(color,vec3(1.4/2.4)),vec3(1./12.92),color<=vec3(.0031308));
}
// Display-referred `color` as the output takes it, dithered at the output
// pixel `frag_coord` as Bevy's tonemapping_frag.wesl does, against banding
// where it quantizes to 8 bits: in the sRGB encoding written here where the
// output stores what is written (OUTPUT_ENCODES_SRGB), as sgl-2d's blit
// encodes for such a surface; else linear, moved by the dither's share of
// the encoding's step there (srgb_step), which is the dither in the sRGB
// encoding its attachment then performs: exactly in the toe, where the
// encoding is linear, and within a hundredth of a code above it, half a
// step's curvature. Bevy dithers in a 2.2 power approximation of the
// encoding, a fifth to two thirds as far in the dark toe (D-117); encoding,
// dithering and decoding here instead took two powers a channel where this
// takes one (D-175).
fn dither(color:vec3<f32>,frag_coord:vec2<f32>)->vec3<f32> {
 let linear=max(color,vec3(0.));
 let noise=screen_space_dither(frag_coord);
 if OUTPUT_ENCODES_SRGB {
  return linear_to_srgb(linear)+noise;
 }
 return max(linear+noise*srgb_step(linear),vec3(0.));
}
// Display-referred `color` written to the output pixel `frag_coord` as the
// tone-mapped target's copy writes it: rounded through half floats as the
// RGBA16F target holds them (within one 8-bit code of it; WGSL leaves the
// conversion's rounding open), then dithered, without an otherwise
// redundant full-resolution image.
fn present_rounded(color:vec3<f32>,frag_coord:vec2<f32>)->vec4<f32> {
 let rg=unpack2x16float(pack2x16float(color.rg));
 let ba=unpack2x16float(pack2x16float(vec2(color.b,1.)));
 return vec4(dither(vec3(rg,ba.x),frag_coord),ba.y);
}
