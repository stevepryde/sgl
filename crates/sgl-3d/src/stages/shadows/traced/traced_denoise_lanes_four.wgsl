// The ray-traced shadow denoiser's lanes (denoise.rs `Shape`): the slots
// of a word one invocation of AMD's port filters
// (ffx_denoiser_shadows_*.wgsl), a lane each of its values. Four here: the
// word's four slots, a texel's channels.
// traced_denoise_lanes_one.wgsl holds the other count; a program takes
// one of them.
alias FfxDnsrFloat=vec4<f32>;
alias FfxDnsrUint=vec4<u32>;
alias FfxDnsrBool=vec4<bool>;
// Each lane's bit in a word of the group's votes.
const FFX_DNSR_LANE_BITS:FfxDnsrUint=vec4(1u,2u,4u,8u);
fn ffx_dnsr_all(lanes:FfxDnsrBool)->bool {
 return all(lanes);
}
fn ffx_dnsr_or(lanes:FfxDnsrUint)->u32 {
 return lanes.x|lanes.y|lanes.z|lanes.w;
}
// The lanes from a texel's channels, the word's slot s in channel s.
fn ffx_dnsr_uint(texel:vec4<u32>)->FfxDnsrUint {
 return texel;
}
fn ffx_dnsr_float(texel:vec4<f32>)->FfxDnsrFloat {
 return texel;
}
fn ffx_dnsr_bool(texel:vec4<bool>)->FfxDnsrBool {
 return texel;
}
// A texel's channels from the lanes.
fn ffx_dnsr_uint_texel(lanes:FfxDnsrUint)->vec4<u32> {
 return lanes;
}
fn ffx_dnsr_float_texel(lanes:FfxDnsrFloat)->vec4<f32> {
 return lanes;
}
fn ffx_dnsr_bool_bits(lanes:FfxDnsrBool)->u32 {
 return ffx_dnsr_or(select(vec4(0u),FFX_DNSR_LANE_BITS,lanes));
}
fn ffx_dnsr_bits_bool(bits:u32)->FfxDnsrBool {
 return (vec4(bits)&FFX_DNSR_LANE_BITS)!=vec4(0u);
}
const FFX_DNSR_LANE_COUNT:u32=4u;
fn ffx_dnsr_pack_scratch(mean:FfxDnsrFloat,variance:FfxDnsrFloat)->FfxDnsrUint {
 return vec4(
  pack2x16float(vec2(mean.x,variance.x)),
  pack2x16float(vec2(mean.y,variance.y)),
  pack2x16float(vec2(mean.z,variance.z)),
  pack2x16float(vec2(mean.w,variance.w)),
 );
}
fn ffx_dnsr_unpack_mean(words:FfxDnsrUint)->FfxDnsrFloat {
 return vec4(
  unpack2x16float(words.x).x,
  unpack2x16float(words.y).x,
  unpack2x16float(words.z).x,
  unpack2x16float(words.w).x,
 );
}
fn ffx_dnsr_unpack_variance(words:FfxDnsrUint)->FfxDnsrFloat {
 return vec4(
  unpack2x16float(words.x).y,
  unpack2x16float(words.y).y,
  unpack2x16float(words.z).y,
  unpack2x16float(words.w).y,
 );
}
