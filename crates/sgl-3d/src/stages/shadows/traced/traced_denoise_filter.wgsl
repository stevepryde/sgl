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
// Wicked pushes it, and whether the pass writes a cleared tile
// (`filter_write_cleared`) one too, where upstream's second pass of three
// alone does not, so that two passes end in one that writes it;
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
override filter_write_cleared:bool;
// The tracing pixels' shading normals the trace writes.
@group(0) @binding(1) var denoise_normal:texture_2d<f32>;
@group(0) @binding(2) var denoise_metadata:texture_2d<u32>;
@group(0) @binding(3) var denoise_input:texture_2d<u32>;
@group(0) @binding(4) var<uniform> traced:TracedParams;
@group(0) @binding(5) var denoise_history:texture_storage_2d<rgba32uint,write>;
@group(0) @binding(6) var<storage,read_write> denoise_output:array<u32>;
// The tracing resolution's linear depth this frame, the sky's where the
// G-buffer drew nothing lit.
@group(0) @binding(7) var denoise_half_depth:texture_2d<f32>;
// The word of the slot table whose slots this chain filters.
@group(0) @binding(8) var<uniform> denoise_word:u32;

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
fn FFX_DNSR_Shadows_ReadDepth(p:vec2<i32>)->f32 {
 return traced_denoise_linear_depth(vec2<u32>(p));
}
fn FFX_DNSR_Shadows_ReadNormals(p:vec2<i32>)->vec3<f32> {
 return traced_denoise_record(vec2<u32>(p)).xyz;
}

// Whether the pixel of linear depth `depth` (FFX_DNSR_Shadows_ReadDepth)
// receives shadows.
fn FFX_DNSR_Shadows_IsShadowReciever(depth:f32)->bool {
 return traced_holds_receiver(depth);
}

// The lanes' mean and variance, packed as the scratch holds them
// (traced_denoise_common.wgsl), and unpacked.
fn FFX_DNSR_Shadows_ReadInput(p:vec2<i32>)->FfxDnsrUint {
 return ffx_dnsr_uint(textureLoad(denoise_input,p,0));
}
fn FFX_DNSR_Shadows_UnpackInput(packed:FfxDnsrUint)->FFX_DNSR_Shadows_Input {
 let input=traced_denoise_unpack(ffx_dnsr_uint_texel(packed));
 return FFX_DNSR_Shadows_Input(input.mean,input.variance);
}

// The metadata of the group's tile `p`: the group's first thread `gtid`
// reads it into the group's memory, one writer, and every thread takes it
// from there, the load synchronising the group.
fn FFX_DNSR_Shadows_ReadTileMetaData(p:u32,gtid:vec2<u32>)->FfxDnsrUint {
 if all(gtid==vec2(0u)) {
  let groups=FFX_DNSR_Shadows_RoundedDivide(FFX_DNSR_Shadows_GetBufferDimensions().x,8u);
  denoise_tile_meta_data=textureLoad(denoise_metadata,vec2(p%groups,p/groups),0);
 }
 return ffx_dnsr_uint(workgroupUniformLoad(&denoise_tile_meta_data));
}

@compute @workgroup_size(8,8) fn traced_denoise_filter(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_id) gtid:vec3<u32>,@builtin(global_invocation_id) did:vec3<u32>) {
 let filtered=FFX_DNSR_Shadows_FilterSoftShadowsPass(gid.xy,gtid.xy,did.xy,filter_write_cleared,filter_step);
 if !filtered.write_results {
  return;
 }
 if !filter_final {
  textureStore(denoise_history,did.xy,traced_denoise_pack(filtered.results.mean,filtered.results.variance));
 } else {
  // final pass:
  // Recover some of the contrast lost during denoising
  let shadow_remap=max(1.2-filtered.results.variance,FfxDnsrFloat(1.));
  let mean=saturate(pow(abs(filtered.results.mean),shadow_remap));
  let size=vec2<u32>(traced.reduced.xy);
  if all(did.xy<size) {
   denoise_output[(did.y*size.x+did.x)*SHADOW_MASK_LAYERS+denoise_word]=traced_pack(ffx_dnsr_float_texel(mean));
  }
 }
}
