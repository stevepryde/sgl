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
// Tracing pixel `p`'s linear depth as the trace records it: its receiver's,
// of either sign, or the sky's (TRACED_SKY_DEPTH) for the sky and unlit
// pixels. Whether it receives shadows is traced_holds_receiver of that
// depth, every pixel but the sky and the unlit, so a pass that has read a
// pixel's depth reads nothing more to know it.
fn traced_denoise_linear_depth(p:vec2<u32>)->f32 {
 return textureLoad(denoise_half_depth,min(p,vec2<u32>(traced.reduced.xy)-1u),0).x;
}
// Tracing pixel `p`'s record in the trace's normals: its shading normal,
// and in the fourth component the pixel of its block it stands for
// (traced_texel_pixel).
fn traced_denoise_record(p:vec2<u32>)->vec4<f32> {
 return textureLoad(denoise_normal,min(p,vec2<u32>(traced.reduced.xy)-1u),0);
}
fn traced_denoise_normal(record:vec4<f32>)->vec3<f32> {
 return record.xyz;
}
// A texel of the denoiser's scratch (denoise.rs `Targets::scratch` /
// `WordTargets::history`): four R32Uint layers, one per slot of the word,
// each holding pack2x16float(mean, variance). One-lane programs touch only
// layer 0 (4 bytes/texel).
struct TracedDenoiseScratch {
 mean:FfxDnsrFloat,
 variance:FfxDnsrFloat,
}
fn traced_denoise_pack(mean_lanes:FfxDnsrFloat,variance_lanes:FfxDnsrFloat)->FfxDnsrUint {
 return ffx_dnsr_pack_scratch(mean_lanes,variance_lanes);
}
fn traced_denoise_unpack(words:FfxDnsrUint)->TracedDenoiseScratch {
 return TracedDenoiseScratch(ffx_dnsr_unpack_mean(words),ffx_dnsr_unpack_variance(words));
}
// The filter passes' tile list (denoise.rs `Targets::filter_tiles`), which
// the tile classification fills and the filter passes read: the tiles
// listed for each word of the slot table, a count a word, then each word's
// entries, an 8×8 group each, its column in the low half and its row in
// the high; and the passes' indirect dispatch over a word's entries
// (`Targets::filter_groups`, four words a slot-table word: the workgroups
// across, down and deep, and padding), in rows of TRACED_FILTER_ROW
// workgroups, so that a list longer than a dispatch's dimension holds is
// dispatched whole.
const TRACED_FILTER_ROW:u32=64u;
// The 8×8 groups of the tracing resolution, across and down.
fn traced_filter_grid()->vec2<u32> {
 return (vec2<u32>(traced.reduced.xy)+7u)/8u;
}
// Where word `word`'s entries begin in the list.
fn traced_filter_entries(word:u32)->u32 {
 let grid=traced_filter_grid();
 return SHADOW_MASK_LAYERS+word*grid.x*grid.y;
}
