// Shared by the ray-traced shadow stage's passes (stages/shadows/traced.rs):
// its parameters, the camera's reconstruction from the G-buffer's depth,
// and Wicked Engine 2ff1d9e's 8-bit packing of a slot's visibility, four
// slots a word of an RGBA32Uint texel (screenspaceshadowCS.hlsl 298–301,
// rtshadow_denoise_temporalCS.hlsl load_shadow and store_shadow; MIT,
// src/LICENSE-wicked.txt). Changed: a visibility packs rounded to the
// nearest step, where Wicked's truncates, so the denoised visibility the
// mask takes is not biased down by up to a step.
struct TracedParams {
 // The camera's view-projection as it rasterized the G-buffer (jittered),
 // inverted, and its view; and the last submitted frame's view in this
 // frame's render frame (this frame's after a restart).
 inverse_view_projection:mat4x4<f32>,
 view:mat4x4<f32>,
 previous_view:mat4x4<f32>,
 // The full (render) and the tracing resolutions: width, height,
 // 1/width, 1/height.
 full:vec4<f32>,
 reduced:vec4<f32>,
 // The camera's position in xyz.
 eye:vec4<f32>,
 // Fast linear depth unpack: `(z * x + y) / (z * z + w)` whenever `z != 0 || w != 0`
 // (every non-oblique perspective or orthographic projection), else fallback to
 // `traced_linear_depth(traced_position(uv, z))`.
 depth_unpack:vec4<f32>,
 // Frames since the stage's history restarted; 0 restarts every slot.
 frame:u32,
 // Turns the rays' draws on the lights from frame to frame.
 seed:u32,
 // 1 where the projection's clip w is the view depth (a perspective
 // projection), so the G-buffer's depth motion is a receiver's change of
 // linear depth, the view rays meet at the eye and a pixel's span grows
 // with the depth; 0 where it carries none (an orthographic projection,
 // whose depth motion is 0, whose view rays run along the camera's axis
 // and whose pixels span the same length at every depth).
 depth_motion:u32,
 // The layer of the depth pair (traced.rs `Targets::depth`) this frame
 // writes; the other holds the last frame's.
 current:u32,
 // Previous-minus-current raster jitter in +y-down UV space, aligning the
 // disocclusion depth read with the previous frame's jittered depth grid.
 jitter_delta:vec2<f32>,
 // Precomputed 2D Sobol (0, 2) temporal shift for `seed` (CPU-computed once per frame).
 sobol:vec2<u32>,
 // Bitmask of slots holding a light (bits 0..15).
 active_slots:u32,
 // Bitmask of words (layers 0..3) holding at least one light.
 active_words:u32,
 // Index of the directional light with DIRECTIONAL_LIGHT_SHADOW, or 2 for none.
 directional_light:u32,
 padding:u32,
}
// The linear depth a texel the G-buffer drew nothing at records, which no
// receiver holds under any projection. A receiver's linear depth says
// nothing else about it: it is negative between an orthographic camera and
// a near plane behind it, and 0 on that camera's plane.
const TRACED_SKY_DEPTH:f32=1e30;
// Whether a tracing texel of linear depth `depth` holds a receiver: not the
// sky, nor a pixel the G-buffer drew nothing lit at, which the trace
// records as the sky (traced_pixel). The passes after weigh no other
// texel's visibility.
fn traced_holds_receiver(depth:f32)->bool {
 return depth<TRACED_SKY_DEPTH;
}
// Wicked's upsample threshold: the weight lost per metre of linear depth
// between a tracing texel and a pixel, and the least weight; how close
// texel depth `a` is to `b`. A texel above the least weight is the pixel's
// surface, to the trace's choice of a block's pixel and to the upsample.
const TRACED_DEPTH_FALLOFF:f32=2.;
const TRACED_LEAST_WEIGHT:f32=.001;
fn traced_closeness(a:f32,b:f32)->f32 {
 return max(TRACED_LEAST_WEIGHT,1.-saturate(abs(a-b)*TRACED_DEPTH_FALLOFF));
}
// The pixels of a tracing texel's 2×2 block, by index: x, then y.
const TRACED_BLOCK_PIXELS:u32=4u;
// Pixel `index` (x, then y) of tracing texel `q`'s 2×2 block, within the
// render size.
fn traced_block_pixel(q:vec2<u32>,index:u32)->vec2<u32> {
 return min(q*2u+vec2(index&1u,index>>1u),vec2<u32>(traced.full.xy)-1u);
}
// The full-resolution pixel tracing texel `q` stands for, whose depth,
// normals and motion every pass takes for it: the pixel of its block whose
// surface it holds (traced_trace.wgsl traced_block_choice), pixel 2q but
// where that holds no receiver or the block holds a feature in front that
// the even pixels miss, whose index in the block the trace records in the
// fourth component of the texel's half-resolution normal, `record`. Its
// rays leave each pixel of that surface in its block in turn
// (traced_block_turn), the pixel it stands for in a restart's frame.
fn traced_texel_pixel(q:vec2<u32>,record:vec4<f32>)->vec2<u32> {
 return traced_block_pixel(q,u32(round(record.w)));
}
// Wicked's globals.hlsli reconstruct_position: the world position of the
// G-buffer's device depth `z` at full-resolution `uv`.
fn traced_position(uv:vec2<f32>,z:f32)->vec3<f32> {
 let h=traced.inverse_view_projection*vec4(uv.x*2.-1.,(1.-uv.y)*2.-1.,z,1.);
 return h.xyz/h.w;
}
// Metres along the camera's view axis to `position`, whatever its
// projection.
fn traced_linear_depth(position:vec3<f32>)->f32 {
 return -(traced.view*vec4(position,1.)).z;
}
// Metres along the camera's view axis for G-buffer device depth `z` at
// full-resolution `pixel`: uses the exact 3-instruction projection unpack
// for every non-oblique perspective or orthographic camera, falling back
// to full matrix unprojection otherwise.
fn traced_depth_to_linear(pixel:vec2<u32>,z:f32)->f32 {
 let du=traced.depth_unpack;
 if du.z!=0. || du.w!=0. {
  return (z*du.x+du.y)/(z*du.z+du.w);
 }
 return traced_linear_depth(traced_position((vec2<f32>(pixel)+.5)*traced.full.zw,z));
}
// The view's extent under a projection whose view rays are parallel
// (TracedParams.depth_motion 0, orthographic): the smaller of its width and
// height in metres, the same at every depth, which NRD takes for such a
// view's frustum size where it takes the frustum's at a pixel's depth under
// a perspective one (NVIDIA-RTX/NRD 5a28bc7 Shaders/Common.hlsli
// GetFrustumSize, with Source/Sigma.cpp's gMinRectDimMulUnproject; read for
// the practice, none of its code is here). Clip x and y each run 2 across
// the view, and the inverse view-projection's first two columns are what a
// step of 1 in each moves a point in the world.
fn traced_view_extent()->f32 {
 return 2.*min(length(traced.inverse_view_projection[0].xyz),length(traced.inverse_view_projection[1].xyz));
}
// The linear depth a receiver had from the last submitted frame's view,
// and whether it had one: no value of the depth says it had none, a
// receiver's being of either sign (TRACED_SKY_DEPTH).
struct TracedPreviousDepth {
 depth:f32,
 known:bool,
}
// The linear depth that the receiver of linear depth `depth` at world
// `position` had from the last submitted frame's view, which the
// denoiser's tile classification compares with the stage's own last-frame
// depth where its history lies: its depth now plus the G-buffer's depth motion `motion`
// (gbuffer.wgsl; NRD's viewZprev = viewZ + motion.z), which holds the
// camera's travel and the surface's own, so a surface the camera follows
// keeps its history as a still one does, as ambient occlusion's temporal
// pass and the reflections take it; none, no history, where that depth
// motion is invalid (on or behind the previous camera). Under a projection
// whose clip w is no view depth (TracedParams.depth_motion 0,
// orthographic), the camera's reprojection of `position`, right for still
// surfaces alone, which every receiver has, behind the previous camera's
// plane as in front of it.
fn traced_previous_depth(depth:f32,motion:vec4<f32>,position:vec3<f32>)->TracedPreviousDepth {
 if traced.depth_motion==0u {
  return TracedPreviousDepth(-(traced.previous_view*vec4(position,1.)).z,true);
 }
 return TracedPreviousDepth(depth+motion.z,motion.w>0.);
}
// A word's four slots' visibility: word w holds the slots of the mask's
// layer w (shadow_mask_layer_slots), channel i's in bits 8i to 8i + 7, so
// the passes read and write a word's four slots together, as the layer
// holds them in its channels: the trace's hits, and the denoised
// visibility the denoiser's last pass writes and the upsample reads.
const TRACED_CHANNEL_SHIFTS:vec4<u32>=vec4(0u,8u,16u,24u);
fn traced_unpack(word:u32)->vec4<f32> {
 return vec4<f32>((vec4(word)>>TRACED_CHANNEL_SHIFTS)&vec4(0xffu))/255.;
}
fn traced_pack(visibility:vec4<f32>)->u32 {
 let bytes=vec4<u32>(round(saturate(visibility)*255.))<<TRACED_CHANNEL_SHIFTS;
 return bytes.x|bytes.y|bytes.z|bytes.w;
}
