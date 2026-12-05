// The ray-traced shadow stage's denoiser, its first pass (the
// architecture's Ray-traced shadows): AMD's tile classification over one
// word's slots (`denoise_word`, the mask's layer), in one invocation, a
// slot a lane of the program's lanes (traced_denoise_lanes_*.wgsl). Group
// 0 is the pass's own, a chain's targets and word.
//
// Ports Wicked Engine 2ff1d9e's rtshadow_denoise_tileclassificationCS.hlsl
// (MIT, src/LICENSE-wicked.txt): the callbacks AMD's
// ffx_denoiser_shadows_tileclassification.h takes, over the stage's
// targets, under INVERTED_DEPTH_RANGE. Changed at the port boundary: the
// slots in one invocation, a slot a lane of the port's values
// (ffx_denoiser_shadows_tileclassification.wgsl), where Wicked dispatches
// each with its index pushed (rtshadow_denoise_lightindex), so the tile
// masks, metadata and history hold the four slots in one texel's
// channels, a lane's its own, and one lane leaves the others zero; every
// word that holds a light is classified, by a chain of its own targets,
// where Wicked denoises its first four lights and blends the others
// temporally (D-101);
// depth and motion are the G-buffer's at the pixel each tracing pixel
// stands for (traced_texel_pixel; Wicked's reads at did * 2), its normals the trace's
// half-resolution copy, as Wicked's (traced_denoise_common.wgsl), each
// read once a pixel (FFX_DNSR_Shadows_Surface, D-118), where Wicked's
// callbacks each load what they need; the
// previous depth is the stage's own, linear, and the depth a pixel's
// surface is expected to have had there is its own (traced_previous_depth:
// its linear depth plus the G-buffer's depth motion), where Wicked's
// reprojects its current point through the camera alone
// (FFX_DNSR_Shadows_GetReprojectionMatrix), which rejects the moments of a
// surface the camera follows in every frame it travels along its view
// axis by more than about 1% of the surface's depth; a pixel the trace found
// nothing lit at reads as the sky, as the trace records it; AMD's kernel
// weights are constants (ffx_denoiser_shadows_tileclassification.wgsl);
// a slot's first frame is the stage's history restarting or the slot's
// light changing (ShadowMaskSlots.restart), whose previous moments read as
// zero, as Wicked clears its resources on its first frame; the history is
// sampled bilinearly from the scratch's two packed halves a lane
// (traced_denoise_common.wgsl), where Wicked keeps it in R16G16 and
// samples it through a linear sampler; the previous moments are read
// where the history is, their mean and spread by Catmull-Rom and their
// count bilinearly (FFX_DNSR_Shadows_ReadPreviousMomentsBuffer, D-147),
// where Wicked loads the texel the history's point falls in; and
// the moments are kept in RGBA16F, a layer a moment (mean, variance and
// temporal sample count) and a slot a channel, a lane its own, where Wicked
// keeps R11G11B10 a light (D-146).
@group(0) @binding(0) var denoise_depth:texture_depth_2d;
// The tracing pixels' shading normals the trace writes.
@group(0) @binding(1) var denoise_normal:texture_2d<f32>;
// Every word's tile masks, a layer a word.
@group(0) @binding(2) var denoise_tiles:texture_2d_array<u32>;
@group(0) @binding(3) var denoise_moments_previous:texture_2d_array<f32>;
@group(0) @binding(4) var denoise_history:texture_2d<u32>;
@group(0) @binding(5) var denoise_previous_depth:texture_2d<f32>;
@group(0) @binding(6) var denoise_motion:texture_2d<f32>;
@group(0) @binding(7) var<uniform> traced:TracedParams;
@group(0) @binding(8) var<uniform> shadow_mask_slots:ShadowMaskSlots;
@group(0) @binding(9) var denoise_metadata:texture_storage_2d<rgba32uint,write>;
@group(0) @binding(10) var denoise_reprojection:texture_storage_2d<rgba32uint,write>;
@group(0) @binding(11) var denoise_moments:texture_storage_2d_array<rgba16float,write>;
// The tracing resolution's linear depth this frame, the sky's where the
// G-buffer drew nothing lit.
@group(0) @binding(12) var denoise_half_depth:texture_2d<f32>;
// The word of the slot table, the mask's layer, whose slots this chain
// filters.
@group(0) @binding(13) var<uniform> denoise_word:u32;

// Whether this is each of the word's slots' first frame: the stage's
// history restarted, or the slot's light changed.
fn FFX_DNSR_Shadows_IsFirstFrame()->FfxDnsrBool {
 let restart=((vec4(shadow_mask_slots.restart)>>shadow_mask_layer_slots(denoise_word))&vec4(1u))!=vec4(0u);
 return ffx_dnsr_bool(vec4(traced.frame==0u)|restart);
}
fn FFX_DNSR_Shadows_GetBufferDimensions()->vec2<u32> {
 return vec2<u32>(traced.reduced.xy);
}
fn FFX_DNSR_Shadows_GetInvBufferDimensions()->vec2<f32> {
 return traced.reduced.zw;
}
// The unit vector from `world_position` back along its pixel's view ray:
// toward the eye where the rays meet there (a projection whose clip w is
// the view depth, TracedParams.depth_motion), and along the camera's axis
// under any other, an orthographic camera's rays being parallel. Its eye
// lies on one of them alone, and in front of the receivers behind its
// plane, which a vector toward it reads as facing away from the view.
fn FFX_DNSR_Shadows_GetViewDirection(world_position:vec3<f32>)->vec3<f32> {
 if traced.depth_motion==0u {
  return normalize(vec3(traced.view[0].z,traced.view[1].z,traced.view[2].z));
 }
 return normalize(traced.eye.xyz-world_position);
}
// The length AMD's depth tolerance is a share of, for a surface expected at
// linear depth `expected_depth`: the depth's magnitude where the view rays
// meet at the eye, upstream's own rule (a pixel's span there grows with the
// depth, and the depth error with it), and the view's extent under any
// other projection (traced_view_extent), where the depth is the distance
// from the camera's plane and says nothing of a pixel's span: a share of it
// fell to nothing at the plane, so receivers near it restarted whenever the
// camera moved, and grew without bound behind a camera set far back, so a
// surface revealed there kept what covered it (D-136).
fn FFX_DNSR_Shadows_GetDepthToleranceScale(expected_depth:f32)->f32 {
 if traced.depth_motion==0u {
  return traced_view_extent();
 }
 return abs(expected_depth);
}
fn FFX_DNSR_Shadows_GetViewProjectionInverse()->mat4x4<f32> {
 return traced.inverse_view_projection;
}
fn FFX_DNSR_Shadows_GetJitterDelta()->vec2<f32> {
 return traced.jitter_delta;
}
fn FFX_DNSR_Shadows_ReadPreviousLinearDepth(idx:vec2<i32>)->f32 {
 let last=vec2<i32>(FFX_DNSR_Shadows_GetBufferDimensions())-1;
 return textureLoad(denoise_previous_depth,clamp(idx,vec2(0),last),0).x;
}
// The absolute difference between `expected` and the previous frame's linear
// depth at `previous_depth_uv` (the unjittered motion reprojection shifted
// by `traced.jitter_delta` onto the previous frame's jittered depth grid).
// Evaluates the nearest texel (preserving silhouette boundaries against sky
// or background) and, when all four bilinear taps are valid receivers, the
// plane-exact bilinear depth (harmonic in linear depth under perspective,
// where 1/Z is affine in screen UV; linear under orthographic, where Z is
// affine and may be negative), taking the smaller discrepancy.
fn FFX_DNSR_Shadows_PreviousDepthDifference(previous_depth_uv:vec2<f32>,expected:f32)->f32 {
 let dims=vec2<f32>(FFX_DNSR_Shadows_GetBufferDimensions());
 let pos=previous_depth_uv*dims-.5;
 let base=vec2<i32>(floor(pos));
 let f=pos-floor(pos);
 let d00=FFX_DNSR_Shadows_ReadPreviousLinearDepth(base);
 let d10=FFX_DNSR_Shadows_ReadPreviousLinearDepth(base+vec2(1,0));
 let d01=FFX_DNSR_Shadows_ReadPreviousLinearDepth(base+vec2(0,1));
 let d11=FFX_DNSR_Shadows_ReadPreviousLinearDepth(base+vec2(1,1));
 let near_x0=select(d00,d10,f.x>=.5);
 let near_x1=select(d01,d11,f.x>=.5);
 let nearest=select(near_x0,near_x1,f.y>=.5);
 var diff=select(TRACED_SKY_DEPTH,abs(nearest-expected),traced_holds_receiver(nearest));
 if traced_holds_receiver(d00) && traced_holds_receiver(d10) && traced_holds_receiver(d01) && traced_holds_receiver(d11) {
  let w00=(1.-f.x)*(1.-f.y);
  let w10=f.x*(1.-f.y);
  let w01=(1.-f.x)*f.y;
  let w11=f.x*f.y;
  if traced.depth_motion==0u {
   let interp=w00*d00+w10*d10+w01*d01+w11*d11;
   diff=min(diff,abs(interp-expected));
  } else {
   let min_d=min(min(d00,d10),min(d01,d11));
   let max_d=max(max(d00,d10),max(d01,d11));
   if min_d>0. && max_d<=min_d*2. {
    let interp=1./(w00/d00+w10/d10+w01/d01+w11/d11);
    diff=min(diff,abs(interp-expected));
   }
  }
 }
 return diff;
}

// Tracing pixel `did`'s linear depth, the sky's for the sky and unlit pixels, which
// says whether it receives shadows (FFX_DNSR_Shadows_IsShadowReciever) and
// is its surface's (FFX_DNSR_Shadows_ReadSurface): read once, before the
// group's skips, which need no more of a pixel.
fn FFX_DNSR_Shadows_ReadReceiverDepth(did:vec2<u32>)->f32 {
 return traced_denoise_linear_depth(did);
}
fn FFX_DNSR_Shadows_IsShadowReciever(receiver_depth:f32)->bool {
 return traced_holds_receiver(receiver_depth);
}
// What AMD's callbacks read of a tracing pixel's surface, each texture
// read once (FFX_DNSR_Shadows_ReadSurface), where a callback each loaded
// what it needed: the trace's normals four times, for the normal and
// three times for the pixel they record, its linear depth three, and the
// G-buffer's motion twice.
struct FFX_DNSR_Shadows_Surface {
 // The G-buffer's depth at the full-resolution pixel the tracing pixel
 // stands for (traced_texel_pixel), the sky's (0) where the trace found
 // nothing lit, so that an unlit pixel is no receiver: the reprojection
 // reconstructs its position from it.
 depth:f32,
 // Its linear depth, the sky's for the sky and unlit pixels.
 linear_depth:f32,
 // Its shading normal.
 normals:vec3<f32>,
 // The G-buffer's motion at that full-resolution pixel: the velocity in
 // UV, and the depth motion with its validity (traced_previous_depth).
 motion:vec4<f32>,
}
// Tracing pixel `did`'s surface, of linear depth `receiver_depth`
// (FFX_DNSR_Shadows_ReadReceiverDepth); past the tracing size, the render
// size's last pixel's.
fn FFX_DNSR_Shadows_ReadSurface(did:vec2<u32>,receiver_depth:f32)->FFX_DNSR_Shadows_Surface {
 let record=traced_denoise_record(did);
 let pixel=traced_texel_pixel(did,record);
 let depth=select(0.,textureLoad(denoise_depth,pixel,0),traced_holds_receiver(receiver_depth));
 return FFX_DNSR_Shadows_Surface(depth,receiver_depth,record.xyz,textureLoad(denoise_motion,pixel,0));
}
fn FFX_DNSR_Shadows_ReadDepth(surface:FFX_DNSR_Shadows_Surface)->f32 {
 return surface.depth;
}
fn FFX_DNSR_Shadows_ReadNormals(surface:FFX_DNSR_Shadows_Surface)->vec3<f32> {
 return surface.normals;
}
fn FFX_DNSR_Shadows_ReadVelocity(surface:FFX_DNSR_Shadows_Surface)->vec2<f32> {
 return surface.motion.xy;
}
// The linear depth `surface`, at `world_position`, had from the last
// submitted frame's view, and whether it had one.
alias FFX_DNSR_Shadows_PreviousLinearDepth=TracedPreviousDepth;
fn FFX_DNSR_Shadows_GetPreviousLinearDepth(surface:FFX_DNSR_Shadows_Surface,world_position:vec3<f32>)->FFX_DNSR_Shadows_PreviousLinearDepth {
 return traced_previous_depth(surface.linear_depth,surface.motion,world_position);
}
// The word's slots' masks of an 8×4 tile, a lane each.
fn FFX_DNSR_Shadows_ReadRaytracedShadowMask(linear_tile_index:u32)->FfxDnsrUint {
 let tiles=FFX_DNSR_Shadows_RoundedDivide(FFX_DNSR_Shadows_GetBufferDimensions().x,8u);
 return ffx_dnsr_uint(textureLoad(denoise_tiles,vec2(linear_tile_index%tiles,linear_tile_index/tiles),denoise_word,0));
}
// Each slot's previous moments at `texel`, clamped to the edge, its lane's
// channel of each moment's layer.
fn traced_denoise_moments(texel:vec2<i32>)->FFX_DNSR_Shadows_Moments {
 let last=vec2<i32>(FFX_DNSR_Shadows_GetBufferDimensions())-1;
 let clamped=clamp(texel,vec2(0),last);
 return FFX_DNSR_Shadows_Moments(
  ffx_dnsr_float(textureLoad(denoise_moments_previous,clamped,0u,0)),
  ffx_dnsr_float(textureLoad(denoise_moments_previous,clamped,1u,0)),
  ffx_dnsr_float(textureLoad(denoise_moments_previous,clamped,2u,0)),
 );
}
// The mean squared deviation of the samples moments `moments` hold about
// their mean (their sum of squared deviations over their count), which
// samples of 0 and 1 keep within [0, 1/4] (Popoviciu's bound), so a count
// damped toward 0 (S-21) and its sum, which half floats no longer keep in
// ratio there, give at most that; none where they hold no sample.
fn traced_denoise_spread(moments:FFX_DNSR_Shadows_Moments)->FfxDnsrFloat {
 let spread=clamp(moments.s/moments.count,FfxDnsrFloat(0.),FfxDnsrFloat(.25));
 return select(spread,FfxDnsrFloat(0.),moments.count<=FfxDnsrFloat(0.));
}
// The texels along a side of the 4×4 about a reprojected point that the
// previous moments' read weighs (AR-12): the bilinear pair, and one either
// side of it.
const TRACED_DENOISE_MOMENT_SIDE:i32=4;
// The Catmull-Rom weights of the four texels along an axis about a point
// at fraction `t` from the first of the bilinear pair to the second: 1 on
// that texel at 0 and on the second at 1, the weights summing to 1 at
// every fraction and their weighted offset `t` (the cubic reproduces a
// line).
fn traced_catmull_rom(t:f32)->vec4<f32> {
 return vec4(t*(-.5+t*(1.-.5*t)),1.+t*t*(-2.5+1.5*t),t*(.5+t*(2.-1.5*t)),t*t*(-.5+.5*t));
}
// Each slot's previous moments at `history_uv`, where the history is read,
// zero in its first frame: the mean and the spread (traced_denoise_spread)
// by Catmull-Rom over the twelve texels about the point (the 4×4 less its
// corners, renormalised, as Jimenez's five-tap Catmull-Rom history drops
// them), each held to its bound, and the count bilinearly from the four
// about it, the sum of squared deviations their product. AMD and Wicked
// load the moments at the texel `history_uv` falls in, which holds them
// still under any motion of less than half a texel a frame while the image
// moves on, so the variance the filters weigh their neighbours by trailed a
// slow pan and pulled its shadow back by about a pixel; bilinear reads,
// whose step of a small fraction a frame spreads what they carry to one
// side, put it ahead by up to two thirds of one (D-147, the register's
// S-38).
fn FFX_DNSR_Shadows_ReadPreviousMomentsBuffer(history_uv:vec2<f32>)->FFX_DNSR_Shadows_Moments {
 let position=history_uv*vec2<f32>(FFX_DNSR_Shadows_GetBufferDimensions())-.5;
 let corner=vec2<i32>(floor(position))-1;
 let fraction=position-floor(position);
 let cubic_x=traced_catmull_rom(fraction.x);
 let cubic_y=traced_catmull_rom(fraction.y);
 let linear_x=vec4(0.,1.-fraction.x,fraction.x,0.);
 let linear_y=vec4(0.,1.-fraction.y,fraction.y,0.);
 var mean=FfxDnsrFloat(0.);
 var spread=FfxDnsrFloat(0.);
 var count=FfxDnsrFloat(0.);
 var total=0.;
 let edge=TRACED_DENOISE_MOMENT_SIDE-1;
 for (var j=0;j<TRACED_DENOISE_MOMENT_SIDE;j++) {
  for (var i=0;i<TRACED_DENOISE_MOMENT_SIDE;i++) {
   if (i==0 || i==edge) && (j==0 || j==edge) {
    continue;
   }
   let moments=traced_denoise_moments(corner+vec2(i,j));
   let weight=cubic_x[i]*cubic_y[j];
   mean+=moments.m*weight;
   spread+=traced_denoise_spread(moments)*weight;
   count+=moments.count*(linear_x[i]*linear_y[j]);
   total+=weight;
  }
 }
 mean=saturate(mean/total);
 spread=clamp(spread/total,FfxDnsrFloat(0.),FfxDnsrFloat(.25));
 let first=FFX_DNSR_Shadows_IsFirstFrame();
 return FFX_DNSR_Shadows_Moments(
  select(mean,FfxDnsrFloat(0.),first),
  select(spread*count,FfxDnsrFloat(0.),first),
  select(count,FfxDnsrFloat(0.),first),
 );
}
// The history's means at `texel`, a slot a lane.
fn traced_denoise_history(texel:vec2<i32>)->FfxDnsrFloat {
 let last=vec2<i32>(FFX_DNSR_Shadows_GetBufferDimensions())-1;
 return traced_denoise_unpack(textureLoad(denoise_history,clamp(texel,vec2(0),last),0)).mean;
}
// The history's means at `history_uv`, filtered bilinearly and clamped to
// the edge, as Wicked's sampler_linear_clamp filters it, from its four
// texels about it.
fn FFX_DNSR_Shadows_ReadHistory(history_uv:vec2<f32>)->FfxDnsrFloat {
 let dims=vec2<f32>(FFX_DNSR_Shadows_GetBufferDimensions());
 let position=history_uv*dims-.5;
 let base=vec2<i32>(floor(position));
 let fraction=position-floor(position);
 let top=mix(traced_denoise_history(base),traced_denoise_history(base+vec2(1,0)),fraction.x);
 let bottom=mix(traced_denoise_history(base+vec2(0,1)),traced_denoise_history(base+vec2(1,1)),fraction.x);
 return mix(top,bottom,fraction.y);
}

fn FFX_DNSR_Shadows_WriteReprojectionResults(did:vec2<u32>,mean:FfxDnsrFloat,variance:FfxDnsrFloat) {
 textureStore(denoise_reprojection,did,traced_denoise_pack(mean,variance));
}
// Each slot's moments in its lane's channel of each moment's layer; one
// lane leaves the word's other slots, which then hold no light, zero.
fn FFX_DNSR_Shadows_WriteMoments(did:vec2<u32>,m:FfxDnsrFloat,s:FfxDnsrFloat,count:FfxDnsrFloat) {
 textureStore(denoise_moments,did,0u,ffx_dnsr_float_texel(m));
 textureStore(denoise_moments,did,1u,ffx_dnsr_float_texel(s));
 textureStore(denoise_moments,did,2u,ffx_dnsr_float_texel(count));
}
fn FFX_DNSR_Shadows_WriteMetadata(idx:u32,mask:FfxDnsrUint) {
 let groups=FFX_DNSR_Shadows_RoundedDivide(FFX_DNSR_Shadows_GetBufferDimensions().x,8u);
 textureStore(denoise_metadata,vec2(idx%groups,idx/groups),ffx_dnsr_uint_texel(mask));
}

@compute @workgroup_size(64) fn traced_denoise_tile_classification(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_index) group_index:u32) {
 FFX_DNSR_Shadows_TileClassification(group_index,gid.xy);
}
