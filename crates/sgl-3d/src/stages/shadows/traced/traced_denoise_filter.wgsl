// The ray-traced shadow stage's denoiser, its filter passes (the
// architecture's Ray-traced shadows): AMD's edge-stopping filter over one
// word's slots (`denoise_word`), in one invocation, a slot a lane of the
// program's lanes (traced_denoise_lanes_*.wgsl), at step `filter_step`
// (1, 2 and then 4, denoise.rs `Shape`). Each pass but the last keeps its
// result for the next, and the first's for the next frame's tile
// classification; the last (`filter_final`) recovers some of the contrast
// the filtering took and writes the word's denoised visibility. Group 0 is
// the pass's own, a chain's targets and word.
//
// Ports Wicked Engine 2ff1d9e's rtshadow_denoise_filterCS.hlsl (MIT,
// src/LICENSE-wicked.txt): the callbacks AMD's
// ffx_denoiser_shadows_filter.h takes, its depth similarity's sigma of 1,
// and the last pass's contrast recovery (79–82). Changed at the port
// boundary: the slots in one invocation, a slot a lane of the port's
// values (ffx_denoiser_shadows_filter.wgsl), where Wicked dispatches each
// light, so the metadata, input and history hold the four slots in one
// texel's channels, a lane's its own; the step a pipeline constant, where
// Wicked pushes it; a workgroup a group the tile classification listed,
// one with a lane that is not cleared, dispatched indirectly over its list
// (traced_denoise_common.wgsl, #1079), where Wicked's passes cover the
// tracing resolution and skip the cleared tiles, whose values the tile
// classification writes for every pass here, so a listed group's
// neighbours read as they did;
// depth and normals the trace's copies at the tracing resolution
// (traced_denoise_common.wgsl): the depth linear already, so AMD's
// linearisation through the inverse projection is not applied, and a
// pixel the trace found nothing lit at reading as the sky, whose depth no
// receiver holds (TRACED_SKY_DEPTH); the tile's
// metadata read by the group's first thread and taken by every thread
// through workgroupUniformLoad, which synchronises the group, where each
// thread stored its own read of it to the group's memory at once; and the
// denoised visibility written as word `denoise_word` of the tracing pixel's
// four, slot 4w + s in byte s of word w, as the trace packs its words and
// the upsample reads them, where Wicked writes a channel a light.
override filter_step:u32;
override filter_final:bool;
// The tracing pixels' packed shading normals the trace writes.
@group(0) @binding(1) var denoise_normal:texture_2d<f32>;
@group(0) @binding(2) var denoise_metadata:texture_2d<u32>;
@group(0) @binding(3) var denoise_input:texture_2d_array<u32>;
@group(0) @binding(4) var<uniform> traced:TracedParams;
@group(0) @binding(5) var denoise_history:texture_storage_2d_array<r32uint,write>;
@group(0) @binding(6) var<storage,read_write> denoise_output:array<u32>;
// The tracing resolution's linear depth this frame, the sky's where the
// G-buffer drew nothing lit.
@group(0) @binding(7) var denoise_half_depth:texture_2d<f32>;
// The word of the slot table whose slots this chain filters.
@group(0) @binding(8) var<uniform> denoise_word:u32;
// The groups the tile classification listed for the passes
// (traced_denoise_common.wgsl).
@group(0) @binding(9) var<storage,read> denoise_filter_tiles:array<u32>;

// The group's tile metadata, which its first thread reads for all of it
// (FFX_DNSR_Shadows_ReadTileMetaData).
var<workgroup> denoise_tile_meta_data:vec4<u32>;

fn FFX_DNSR_Shadows_GetBufferDimensions()->vec2<u32> {
 return vec2<u32>(traced.reduced.xy);
}
fn FFX_DNSR_Shadows_GetInvBufferDimensions()->vec2<f32> {
 return traced.reduced.zw;
}
fn FFX_DNSR_Shadows_GetDepthSimilaritySigma()->f32 {
 return 1.;
}

// Linear, the sky's for the sky and unlit pixels.
// `p` is already clamped to `[0, reduced - 1]` by `FFX_DNSR_Shadows_LoadTexel`.
fn FFX_DNSR_Shadows_ReadDepth(p:vec2<i32>)->f32 {
 return textureLoad(denoise_half_depth,p,0).x;
}
fn FFX_DNSR_Shadows_ReadNormals(p:vec2<i32>)->vec3<f32> {
 return textureLoad(denoise_normal,p,0).xyz;
}

// Whether the pixel of linear depth `depth` (FFX_DNSR_Shadows_ReadDepth)
// receives shadows.
fn FFX_DNSR_Shadows_IsShadowReciever(depth:f32)->bool {
 return traced_holds_receiver(depth);
}

// The lanes' mean and variance, packed as the scratch holds them
// (traced_denoise_common.wgsl), and unpacked.
fn FFX_DNSR_Shadows_ReadInput(p:vec2<i32>)->FfxDnsrUint {
 var words=vec4(textureLoad(denoise_input,p,0u,0).x,0u,0u,0u);
 if FFX_DNSR_LANE_COUNT>1u {
  words.y=textureLoad(denoise_input,p,1u,0).x;
  words.z=textureLoad(denoise_input,p,2u,0).x;
  words.w=textureLoad(denoise_input,p,3u,0).x;
 }
 return ffx_dnsr_uint(words);
}
fn FFX_DNSR_Shadows_UnpackInput(packed:FfxDnsrUint)->FFX_DNSR_Shadows_Input {
 let input=traced_denoise_unpack(packed);
 return FFX_DNSR_Shadows_Input(input.mean,input.variance);
}
fn FFX_DNSR_Shadows_UnpackVariance(packed:FfxDnsrUint)->FfxDnsrFloat {
 return ffx_dnsr_unpack_variance(packed);
}

// The metadata of the group's tile `gid`: the group's first thread `gtid`
// reads it into the group's memory, one writer, and every thread takes it
// from there, the load synchronising the group.
fn FFX_DNSR_Shadows_ReadTileMetaData(gid:vec2<u32>,gtid:vec2<u32>)->FfxDnsrUint {
 if all(gtid==vec2(0u)) {
  denoise_tile_meta_data=textureLoad(denoise_metadata,gid,0);
 }
 return ffx_dnsr_uint(workgroupUniformLoad(&denoise_tile_meta_data));
}

// A workgroup is an entry of the word's list, in rows of TRACED_FILTER_ROW:
// the group it names, or nothing past the list's end, where the dispatch's
// last row runs on.
@compute @workgroup_size(8,8) fn traced_denoise_filter(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) gtid:vec3<u32>) {
 let entry=group.y*TRACED_FILTER_ROW+group.x;
 if entry>=denoise_filter_tiles[denoise_word] {
  return;
 }
 let listed=denoise_filter_tiles[traced_filter_entries(denoise_word)+entry];
 let gid=vec2(listed&0xffffu,listed>>16u);
 let did=gid*8u+gtid.xy;
 let filtered=FFX_DNSR_Shadows_FilterSoftShadowsPass(gid,gtid.xy,did,filter_step);
 if !filter_final {
  let packed=ffx_dnsr_uint_texel(traced_denoise_pack(filtered.mean,filtered.variance));
  textureStore(denoise_history,did,0u,vec4(packed.x,0u,0u,0u));
  if FFX_DNSR_LANE_COUNT>1u {
   textureStore(denoise_history,did,1u,vec4(packed.y,0u,0u,0u));
   textureStore(denoise_history,did,2u,vec4(packed.z,0u,0u,0u));
   textureStore(denoise_history,did,3u,vec4(packed.w,0u,0u,0u));
  }
 } else {
  // final pass:
  // Recover some of the contrast lost during denoising; skip pow when every
  // lane is already 0 or 1 (cleared, fully lit, or fully shadowed texels).
  let raw_mean=abs(filtered.mean);
  var mean=saturate(raw_mean);
  if !ffx_dnsr_all((raw_mean<=FfxDnsrFloat(0.)) | (raw_mean>=FfxDnsrFloat(1.))) {
   let shadow_remap=max(1.2-filtered.variance,FfxDnsrFloat(1.));
   mean=saturate(pow(raw_mean,shadow_remap));
  }
  let size=vec2<u32>(traced.reduced.xy);
  if all(did<size) {
   denoise_output[denoise_word*(size.x*size.y)+did.y*size.x+did.x]=traced_pack(ffx_dnsr_float_texel(mean));
  }
 }
}
