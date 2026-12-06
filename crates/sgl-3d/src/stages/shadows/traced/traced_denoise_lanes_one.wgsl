// The ray-traced shadow denoiser's lanes (traced_denoise_lanes_four.wgsl):
// one here, the word's first slot, a texel's first channel, the others
// zero; AMD's port then runs as upstream, a light an invocation.
alias FfxDnsrFloat=f32;
alias FfxDnsrUint=u32;
alias FfxDnsrBool=bool;
const FFX_DNSR_LANE_BITS:FfxDnsrUint=1u;
fn ffx_dnsr_all(lanes:FfxDnsrBool)->bool {
 return lanes;
}
fn ffx_dnsr_or(lanes:FfxDnsrUint)->u32 {
 return lanes;
}
fn ffx_dnsr_uint(texel:vec4<u32>)->FfxDnsrUint {
 return texel.x;
}
fn ffx_dnsr_float(texel:vec4<f32>)->FfxDnsrFloat {
 return texel.x;
}
fn ffx_dnsr_bool(texel:vec4<bool>)->FfxDnsrBool {
 return texel.x;
}
fn ffx_dnsr_uint_texel(lanes:FfxDnsrUint)->vec4<u32> {
 return vec4(lanes,0u,0u,0u);
}
fn ffx_dnsr_float_texel(lanes:FfxDnsrFloat)->vec4<f32> {
 return vec4(lanes,0.,0.,0.);
}
fn ffx_dnsr_bool_bits(lanes:FfxDnsrBool)->u32 {
 return u32(lanes);
}
fn ffx_dnsr_bits_bool(bits:u32)->FfxDnsrBool {
 return (bits&1u)!=0u;
}
const FFX_DNSR_LANE_COUNT:u32=1u;
fn ffx_dnsr_pack_scratch(mean:FfxDnsrFloat,variance:FfxDnsrFloat)->FfxDnsrUint {
 return pack2x16float(vec2(mean,variance));
}
fn ffx_dnsr_unpack_mean(word:FfxDnsrUint)->FfxDnsrFloat {
 return unpack2x16float(word).x;
}
fn ffx_dnsr_unpack_variance(word:FfxDnsrUint)->FfxDnsrFloat {
 return unpack2x16float(word).y;
}
