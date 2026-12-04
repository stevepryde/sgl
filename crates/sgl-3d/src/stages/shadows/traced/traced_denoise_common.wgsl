// Shared by the ray-traced shadow stage's denoiser passes
// (traced_denoise_tileclassification.wgsl, traced_denoise_filter.wgsl):
// the layout of the denoiser's scratch, which both write and read, and
// their reading of the tracing pixels' depth and normals for AMD's
// callbacks, from the copies the trace writes at the tracing resolution,
// where AMD's sample reads its full G-buffer: the linear depth of the
// full-resolution pixel each tracing pixel stands for (traced_texel_pixel),
// where Wicked Engine's denoiser reads pixel 2q's (2ff1d9e
// rtshadow_denoise_tileclassificationCS.hlsl and
// rtshadow_denoise_filterCS.hlsl, `texture_depth[did * 2]`), and the
// shading normals, as Wicked's denoiser reads its half-resolution normals
// copy. Reads `denoise_half_depth` and `denoise_normal`, which each pass's
// bindings declare.
// Tracing pixel `p`'s linear depth, 0 for the sky and unlit pixels, which
// the trace records as the sky's depth.
fn traced_denoise_linear_depth(p:vec2<u32>)->f32 {
 let depth=textureLoad(denoise_half_depth,min(p,vec2<u32>(traced.reduced.xy)-1u),0).x;
 return select(0.,depth,traced_holds_receiver(depth));
}
// Whether a tracing pixel of linear depth `depth`
// (traced_denoise_linear_depth) receives shadows: every pixel but the sky
// and the unlit, so a pass that has read a pixel's depth reads nothing
// more to know it. A receiver on an orthographic camera's own plane, whose
// depth is exactly 0, reads as none, as the filter already weighs it from
// the pixels about it.
fn traced_denoise_receives(depth:f32)->bool {
 return depth!=0.;
}
// Tracing pixel `p`'s record in the trace's normals: its shading normal,
// and in the fourth component the pixel of its block it stands for
// (traced_texel_pixel).
fn traced_denoise_record(p:vec2<u32>)->vec4<f32> {
 return textureLoad(denoise_normal,min(p,vec2<u32>(traced.reduced.xy)-1u),0);
}
// A texel of the denoiser's scratch (denoise.rs `WordTargets::scratch`):
// a word's four slots' mean and variance, a slot a channel, the mean its
// low half and the variance its high (pack2x16float), as Wicked keeps a
// light's in R16G16; the passes' lanes (traced_denoise_lanes_*.wgsl) are
// its first channels, and one lane leaves the others zero.
struct TracedDenoiseScratch {
 mean:FfxDnsrFloat,
 variance:FfxDnsrFloat,
}
fn traced_denoise_pack(mean_lanes:FfxDnsrFloat,variance_lanes:FfxDnsrFloat)->vec4<u32> {
 let mean=ffx_dnsr_float_texel(mean_lanes);
 let variance=ffx_dnsr_float_texel(variance_lanes);
 return vec4(
  pack2x16float(vec2(mean.x,variance.x)),
  pack2x16float(vec2(mean.y,variance.y)),
  pack2x16float(vec2(mean.z,variance.z)),
  pack2x16float(vec2(mean.w,variance.w)),
 );
}
fn traced_denoise_unpack(words:vec4<u32>)->TracedDenoiseScratch {
 let x=unpack2x16float(words.x);
 let y=unpack2x16float(words.y);
 let z=unpack2x16float(words.z);
 let w=unpack2x16float(words.w);
 return TracedDenoiseScratch(ffx_dnsr_float(vec4(x.x,y.x,z.x,w.x)),ffx_dnsr_float(vec4(x.y,y.y,z.y,w.y)));
}
