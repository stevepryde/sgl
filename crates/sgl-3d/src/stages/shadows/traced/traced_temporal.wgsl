// The ray-traced shadow stage's temporal blend (the architecture's
// Ray-traced shadows), at the tracing resolution: each slot's traced
// visibility blended with its history reprojected by the surface's motion.
// Group 0 is the pass's own.
//
// Ports Wicked Engine 2ff1d9e's rtshadow_denoise_temporalCS.hlsl (MIT,
// src/LICENSE-wicked.txt): the current value where the reprojection leaves
// the screen or the history's depth shows another surface; otherwise, per
// slot, a 3×3 neighbourhood's mean and deviation, a
// response from 0.88 to 1 by how much the value changed, refreshed toward
// 0.2 by velocity, Unreal's ghosting fix it cites (101–124). Changed: the
// history is clamped to the neighbourhood's box (the mean within twice
// its deviation, and the current value), which Wicked's ResolverAABB
// computes and then leaves unused, so a shadow that moves takes the
// current value where its history falls outside the box, as Wicked's own
// SSR and RT diffuse temporal passes clamp theirs (ssr_temporalCS.hlsl
// 209, rtdiffuse_temporalCS.hlsl 197), and the box's moments are those of
// the neighbourhood's receivers alone, where Wicked's take all nine, since
// a sky or unlit texel's zeros are no visibility and would widen a thin
// lit feature's box down to a shadow that has gone (#771); the denoised slots
// (TracedParams.denoised) take the denoiser's result as Wicked's first
// four do (74–79), each from its layer where Wicked reads a channel a
// light, and word 0's others, when the denoiser filters slot 0 alone, are
// blended as words 1 to 3 are; a slot whose light changed takes
// its current value
// (ShadowMaskSlots.restart), and so does every slot after the stage's
// history restarts (TracedParams.frame 0); the history is the stage's own
// linear depth at the tracing resolution, where Wicked reads its
// full-resolution depth history, and another surface is told by the test
// AMD's denoiser applies to slots 0 to 3 (temporal_disoccluded) on the
// depth the texel's surface is expected to have had
// (traced_previous_depth), where Wicked's takes a surface more than a
// metre from this frame's linear depth for another, which rejects still
// scenery while the camera travels more than a metre a frame along its
// view axis and lets surfaces under a metre apart far away share history;
// the velocity in tracing pixels is the
// motion at the pixel the texel stands for (traced_texel_pixel), and its
// history the texel whose block holds that pixel's surface at the same
// place in it last frame; the neighbourhood is read
// once and a word's four slots blended at once, where Wicked reads it
// again for each slot, and a word whose slots hold no light is left as
// traced.
@group(0) @binding(0) var temporal_current:texture_2d<u32>;
@group(0) @binding(1) var temporal_history:texture_2d<u32>;
@group(0) @binding(2) var temporal_depth:texture_2d<f32>;
@group(0) @binding(3) var temporal_previous_depth:texture_2d<f32>;
@group(0) @binding(4) var temporal_motion:texture_2d<f32>;
@group(0) @binding(5) var<uniform> traced:TracedParams;
@group(0) @binding(6) var<uniform> shadow_mask_slots:ShadowMaskSlots;
@group(0) @binding(7) var temporal_output:texture_storage_2d<rgba32uint,write>;
// The denoiser's result for the denoised slots, a word a tracing pixel,
// packed as the trace packs its first word.
@group(0) @binding(8) var<storage,read> temporal_denoised:array<u32>;
// The trace's half-resolution normals, whose fourth component records the
// pixel each texel stands for.
@group(0) @binding(9) var temporal_normal:texture_2d<f32>;
// The G-buffer's depth, from which the texel's surface is placed.
@group(0) @binding(10) var temporal_gbuffer_depth:texture_depth_2d;

// Wicked's temporalResponseMin and temporalResponseMax: the history's
// least and greatest share.
const TEMPORAL_RESPONSE_MIN:f32=.88;
const TEMPORAL_RESPONSE_MAX:f32=1.;
// Wicked's temporalScale: the box's half-width in deviations.
const TEMPORAL_SCALE:f32=2.;
// AMD's depth tolerance (FFX_DNSR_Shadows_IsDisoccluded): the share of the
// expected depth by which the history's may differ for a surface facing
// the camera, and for one seen edge on.
const TEMPORAL_DEPTH_TOLERANCE_FACING:f32=1e-2;
const TEMPORAL_DEPTH_TOLERANCE_EDGE_ON:f32=1e-1;
// Wicked's velocity refresh: the response at and beyond this many tracing
// pixels of motion a frame, and that response.
const TEMPORAL_VELOCITY_PIXELS:f32=100.;
const TEMPORAL_VELOCITY_RESPONSE:f32=.2;
// The neighbourhood's offsets: Wicked's 3×3 SampleOffset.
const TEMPORAL_TAPS:u32=9u;
// A word's slots' first and second moments over the neighbourhood's
// receivers, plus an edge-stopped 3x3 spatial filter for non-FFX slots.
struct TemporalMoments {
 m1:mat4x4<f32>,
 m2:mat4x4<f32>,
 spatial:mat4x4<f32>,
 count:f32,
 spatial_weight:f32,
}

// Whether the history whose stored linear depth is `stored` holds another
// surface than the receiver at world `position`, of shading normal
// `normal`, expected to have had linear depth `expected` (0 for none): AMD's
// test, as the denoiser's port runs it for slots 0 to 3
// (ffx_denoiser_shadows_tileclassification.wgsl
// FFX_DNSR_Shadows_IsDisoccluded): a relative difference of 1%, rising to
// 10% as the surface turns edge on, where its depth changes fastest across
// a texel.
fn temporal_disoccluded(expected:f32,stored:f32,position:vec3<f32>,normal:vec3<f32>)->bool {
 let view_direction=normalize(traced.eye.xyz-position);
 let z_alignment=pow(1.-dot(view_direction,normal),8.);
 let tolerance=mix(TEMPORAL_DEPTH_TOLERANCE_FACING,TEMPORAL_DEPTH_TOLERANCE_EDGE_ON,z_alignment);
 return !(expected>0.) || abs(stored-expected)/expected>=tolerance;
}

// Word 0 of the output at tracing texel `texel`: the denoised slots
// (TracedParams.denoised, from slot 0) the denoiser's, the others
// `blended`'s.
fn temporal_word0(blended:u32,texel:vec2<u32>)->u32 {
 let denoised=temporal_denoised[texel.y*u32(traced.reduced.x)+texel.x];
 // The denoised slots' bytes, from byte 0; the whole word where they are
 // its four.
 let mask=select((1u<<(8u*traced.denoised))-1u,0xffffffffu,traced.denoised>=TRACED_DENOISED_SLOTS);
 return (denoised&mask)|(blended&~mask);
}
// `current` with its denoised slots the denoiser's.
fn temporal_denoised_words(current:vec4<u32>,texel:vec2<u32>)->vec4<u32> {
 return vec4(temporal_word0(current.x,texel),current.yzw);
}

@compute @workgroup_size(8,8) fn traced_shadow_temporal(@builtin(global_invocation_id) id:vec3<u32>) {
 let reduced=vec2<u32>(traced.reduced.xy);
 if any(id.xy>=reduced) {
  return;
 }
 let current=textureLoad(temporal_current,id.xy,0);
 let depth=textureLoad(temporal_depth,id.xy,0).x;
 if traced.frame==0u || !traced_holds_receiver(depth) {
  textureStore(temporal_output,id.xy,temporal_denoised_words(current,id.xy));
  return;
 }
 // The texel's surface at the pixel it stands for, where it was last
 // frame.
 let normal=textureLoad(temporal_normal,id.xy,0);
 let pixel=traced_texel_pixel(id.xy,normal);
 let surface_motion=textureLoad(temporal_motion,pixel,0);
 let motion=surface_motion.xy;
 let previous=vec2<f32>(pixel)+.5-motion*traced.full.xy;
 if any(previous<vec2(0.)) || any(previous>=traced.full.xy) {
  textureStore(temporal_output,id.xy,temporal_denoised_words(current,id.xy));
  return;
 }
 // The nearest tracing texel whose block holds a pixel at the same place
 // in it (pixel 2q's for pixel 2q).
 let offset=vec2<f32>(pixel-id.xy*2u);
 let previous_texel=min(vec2<u32>(max(floor((previous-offset)*.5+.25),vec2(0.))),reduced-1u);
 let position=traced_position((vec2<f32>(pixel)+.5)*traced.full.zw,textureLoad(temporal_gbuffer_depth,pixel,0));
 let expected=traced_previous_depth(depth,surface_motion,position);
 if temporal_disoccluded(expected,textureLoad(temporal_previous_depth,previous_texel,0).x,position,normal.xyz) {
  textureStore(temporal_output,id.xy,temporal_denoised_words(current,id.xy));
  return;
 }
 let history=textureLoad(temporal_history,previous_texel,0);
 // The neighbourhood's receivers' first and second moments and edge-stopped
 // spatial filter, each word's four slots at once.
 var moments=TemporalMoments(mat4x4<f32>(),mat4x4<f32>(),mat4x4<f32>(),0.,0.);
 for (var tap=0u;tap<TEMPORAL_TAPS;tap++) {
  let offset=vec2<i32>(i32(tap%3u)-1,i32(tap/3u)-1);
  let texel=clamp(vec2<i32>(id.xy)+offset,vec2(0),vec2<i32>(reduced)-1);
  let tap_depth=textureLoad(temporal_depth,texel,0).x;
  let receiver=select(0.,1.,traced_holds_receiver(tap_depth));
  let samples=traced_unpack_words(textureLoad(temporal_current,texel,0))*receiver;
  moments.m1+=samples;
  for (var word=0u;word<SHADOW_MASK_LAYERS;word++) {
   moments.m2[word]+=samples[word]*samples[word];
  }
  moments.count+=receiver;
  let tap_normal=textureLoad(temporal_normal,texel,0).xyz;
  let w_k=select(select(.25,.5,offset.x==0||offset.y==0),1.,offset.x==0&&offset.y==0);
  let w_d=exp(-abs(tap_depth-depth)/max(.05*depth,.05));
  let w_n=pow(saturate(dot(normal.xyz,tap_normal)),16.);
  let w_s=w_k*w_d*w_n*receiver;
  moments.spatial+=samples*w_s;
  moments.spatial_weight+=w_s;
 }
 let velocity=length(motion*traced.reduced.xy);
 let refresh=saturate(velocity/TEMPORAL_VELOCITY_PIXELS);
 // Word 0 is blended where the denoiser filters slot 0 alone.
 var word0=current.x;
 if traced.denoised<TRACED_DENOISED_SLOTS {
  word0=temporal_blend(0u,current,history,moments,refresh);
 }
 textureStore(temporal_output,id.xy,vec4(
  temporal_word0(word0,id.xy),
  temporal_blend(1u,current,history,moments,refresh),
  temporal_blend(2u,current,history,moments,refresh),
  temporal_blend(3u,current,history,moments,refresh),
 ));
}

// Word `word`'s four slots blended: traced as `current`, `history` the
// reprojected history's words, `moments` the neighbourhood's receivers'.
// A word whose slots hold no light keeps its traced zeros.
fn temporal_blend(word:u32,current:vec4<u32>,history:vec4<u32>,moments:TemporalMoments,refresh:f32)->u32 {
 if all(shadow_mask_slots.lights[word]==vec4(SHADOW_MASK_EMPTY)) {
  return current[word];
 }
 let raw=traced_unpack(current[word]);
 let filtered=select(raw,moments.spatial[word]/max(moments.spatial_weight,1e-6),moments.spatial_weight>0.);
 let mean=moments.m1[word]/moments.count;
 let deviation=sqrt(max(moments.m2[word]/moments.count-mean*mean,vec4(0.)));
 let low=min(mean-TEMPORAL_SCALE*deviation,raw);
 let high=max(mean+TEMPORAL_SCALE*deviation,raw);
 let past=clamp(traced_unpack(history[word]),low,high);
 // Only spatially filter stochastic soft penumbras (where raw 1-spp rays
 // fluctuate against temporal history); hard shadow edges stay exact.
 let noisy=saturate((abs(raw-past)-vec4(.02))*5.)*saturate((deviation-vec4(.05))*5.);
 let value=mix(raw,filtered,noisy);
 let difference=abs(value-past)/max(value,max(past,vec4(.2)));
 let weight=(1.-difference)*(1.-difference);
 let response=mix(mix(vec4(TEMPORAL_RESPONSE_MIN),vec4(TEMPORAL_RESPONSE_MAX),weight),vec4(TEMPORAL_VELOCITY_RESPONSE),refresh);
 let restart=((vec4(shadow_mask_slots.restart)>>shadow_mask_layer_slots(word))&vec4(1u))!=vec4(0u);
 return traced_pack(select(mix(value,past,response),raw,restart));
}
