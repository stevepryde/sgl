// Motion blur: Wicked Engine's tile-max reconstruction filter, after Jimenez
// 2014 ("Next Generation Post Processing in Call of Duty: Advanced Warfare")
// and McGuire et al. 2012 ("A Reconstruction Filter for Plausible Motion
// Blur"), over the antialiased frame (stages/motion_blur.rs).
//
// Ports Wicked Engine 4323a33 WickedEngine/shaders/motionblurCS.hlsl
// (DepthCmp, SpreadCmp, SampleWeight, main and its MOTIONBLUR_CHEAP and
// MOTIONBLUR_EARLYEXIT variants), with globals.hlsli BayerMatrix8 and dither,
// MIT (src/LICENSE-wicked.txt), over the tiles of its tile passes, which
// the shared motion_tiles module ports (shading/motion_tiles.wgsl). Changes:
// - Velocities are blur vectors in pixels of the frame being blurred: the
//   G-buffer's motion times the frame's size and the shutter
//   (`MotionTiles.velocity_scale`), so a pixel blurs over the shutter's share
//   of its motion at any resolution and frame rate. Wicked scales UV velocity
//   by its strength (100 at 60 Hz) and the reciprocal resolution.
// - Samples are eight pairs mirrored about the pixel (Jimenez's mirror
//   filter), each pair's offset jittered within its stratum by interleaved
//   gradient noise, as Jimenez and McGuire jitter sample positions; they span
//   the blur vector. Wicked takes adjacent samples along a span that its blue
//   noise scales.
// - SpreadCmp compares in sample units, as its pixelToSampleUnitsScale
//   parameter names: each pair's offset is its stratum plus its jitter, and
//   each velocity's blur radius (half its length) in pixels is scaled by the
//   samples per pixel of the span, so a spread fades over one sample step.
//   Wicked passes the neighbourhood's speed as every offset and scales UV
//   speeds by 1000. (Jimenez's slides, a 400 MB deck, were not read; the
//   units follow the parameter's name.)
// - Each blur is at most two tiles long, its radius at most a tile, as
//   McGuire et al. 2012 clamp each velocity's radius to the tile size: a 3x3
//   tile neighbourhood carries a velocity one tile. Wicked does not clamp.
// - Depth is linear view depth in metres (shading/depth.wgsl), and
//   DepthCmp's scale is the reciprocal of the nearer of the two depths, as
//   Guertin et al. 2014 ("A Fast and Stable Feature-Aware Motion Blur
//   Filter") make McGuire's soft depth comparison relative: its ramp spans
//   the nearer depth, so a scene's scale does not change which surface is
//   in front. Wicked's depth over its far plane, times the far plane, spans
//   a metre at any depth (D-126).
// - Colour samples are read through an edge-clamping linear sampler at their
//   positions, as Bevy reads them (bevy_post_process motion_blur.wesl and
//   pipeline.rs, main as of 2026-12-05); depth and velocity are read at the
//   texel holding the position. Wicked point-samples all three, so a blur's
//   result stepped by a sample's share as a sample crossed a texel (D-126).
// - One dispatch runs every tile, and each workgroup (inside one tile) takes
//   its tile's variant from the tile's neighbourhood: under a pixel of blur
//   copies (early exit); blurs whose spread (shading/motion_tiles.wgsl) is
//   under a pixel, all within a pixel of the longest or its negation,
//   average along the pixel's own velocity (cheap); else the weighted
//   filter. Wicked lists tiles for three indirect dispatches, with UV
//   thresholds, and takes a tile for the cheap one where the blurs' lengths
//   agree, however their directions cross (D-126).
// - Samples beyond the frame's edge are its edge pixels.
// - The frame's colour is read through finite_scene_color
//   (shading/scene_color.wgsl): a texel of +infinity, which the frame holds
//   unclamped where neither TAA nor FSR ran, would make a sample's weight of
//   0 NaN and carry infinity into every pixel gathering it. main's sampling
//   loop is motionblur_gather, run again with bounded samples only for a
//   pixel whose result is not finite: bounding every sample of every pixel
//   cost 0.3-0.45 ms at 1920x1080 on an Apple M5, where the test costs
//   nothing measurable. Bounded, a colour sample is filtered from bounded
//   texels (shading/scene_color_filter.wgsl bounded_filter).

// The tile passes' bindings 0, 1, 3, 4 and 5 are the motion_tiles module's:
// the filter reads the tile neighbourhoods at 4 and writes the blurred frame
// at 5.
struct MotionBlur {
 // The perspective projection's near plane.
 near:f32,
 // Frames since history restarted, which turn the noise.
 frame:u32,
}
@group(0) @binding(2) var texture_depth:texture_depth_2d;
@group(0) @binding(6) var<uniform> settings:MotionBlur;
@group(0) @binding(7) var sampler_linear_clamp:sampler;

// Wicked's dither: BayerMatrix8[pixel.x % 8][pixel.y % 8], the 8x8 ordered
// dither matrix's entry, 1 to 64, over 65. The entry less 1 interleaves the
// bits of x ^ y and y, each from its lowest as the entry's highest, which
// is how the matrix is built (Bayer 1973); every one of Wicked's 64 is
// that, so the table, a private array each invocation built, is left out.
fn dither(pixel:vec2<u32>)->f32 {
 let y=pixel.y&7u;
 let x=(pixel.x&7u)^y;
 let entry=((x&1u)<<5u)|((y&1u)<<4u)|((x&2u)<<2u)|((y&2u)<<1u)|((x&4u)>>1u)|((y&4u)>>2u);
 return f32(entry+1u)/65.0;
}

// Linear view depth in metres at `pixel` of `frame`, whose depth target's
// last texel is `depth_last`; very far where nothing was drawn.
fn motionblur_lineardepth(pixel:vec2<i32>,frame:MotionFrame,depth_last:vec2<u32>)->f32 {
 let frame_pixel=clamp(pixel,vec2(0),frame.last);
 let texel=min(vec2<u32>((vec2<f32>(frame_pixel)+0.5)*motion_tiles.render_scale),depth_last);
 return linear_depth(settings.near,textureLoad(texture_depth,texel,0));
}

fn DepthCmp(centerDepth:f32,sampleDepth:f32,depthScale:f32)->vec2<f32> {
 return saturate(0.5+vec2(depthScale,-depthScale)*(sampleDepth-centerDepth));
}

fn SpreadCmp(offsetLen:f32,spreadLen:vec2<f32>,pixelToSampleUnitsScale:f32)->vec2<f32> {
 return saturate(pixelToSampleUnitsScale*spreadLen-offsetLen+1.0);
}

fn SampleWeight(centerDepth:f32,sampleDepth:f32,offsetLen:f32,centerSpreadLen:f32,sampleSpreadLen:f32,pixelToSampleUnitsScale:f32,depthScale:f32)->f32 {
 let depthCmp=DepthCmp(centerDepth,sampleDepth,depthScale);
 let spreadCmp=SpreadCmp(offsetLen,vec2(centerSpreadLen,sampleSpreadLen),pixelToSampleUnitsScale);
 return dot(depthCmp,spreadCmp);
}

// The pairs of samples each pixel takes.
const MOTIONBLUR_PAIRS=8;

// The frame's colour filtered at `position`, in pixels, edge pixels beyond
// it; from texels read through finite_scene_color where `bounded`.
fn motionblur_color(position:vec2<f32>,inv_size:vec2<f32>,bounded:bool)->vec3<f32> {
 let uv=position*inv_size;
 if bounded {
  return bounded_filter(input,uv,vec2(0)).rgb;
 }
 return textureSampleLevel(input,sampler_linear_clamp,uv,0.0).rgb;
}

// C0-continuous adaptive Nyquist strata for `sampling_direction` of length
// `speed` (Jimenez 2014 / Guertin et al. 2014): for blurs shorter than
// `2 * MOTIONBLUR_PAIRS` pixels, integrates unit-pixel strata `[i, i + 1]`
// plus a weighted partial tail stratum `[n, half_span]` so existing sample
// positions never jump when a pair is added, and matches the uniform
// `MOTIONBLUR_PAIRS` grid continuously at `speed == 2 * MOTIONBLUR_PAIRS`.
struct MotionBlurStrata {
 pair_count:i32,
 tail_index:i32,
 tail_weight:f32,
 step_dir:vec2<f32>,
 pixel_to_sample_units_scale:f32,
 inv_weight_sum:f32,
}

fn motionblur_strata(sampling_direction:vec2<f32>,speed:f32)->MotionBlurStrata {
 let half_span=0.5*speed;
 let max_pairs_f=f32(MOTIONBLUR_PAIRS);
 if half_span>=max_pairs_f {
  let inv_samples=0.5/max_pairs_f;
  return MotionBlurStrata(
   MOTIONBLUR_PAIRS,
   MOTIONBLUR_PAIRS,
   1.0,
   sampling_direction*inv_samples,
   max_pairs_f/half_span,
   inv_samples,
  );
 }
 let full_pairs=i32(floor(half_span));
 let full_pairs_f=f32(full_pairs);
 let tail=half_span-full_pairs_f;
 let has_tail=tail>1e-5;
 let effective_half=select(full_pairs_f,half_span,has_tail);
 return MotionBlurStrata(
  full_pairs+select(0,1,has_tail),
  full_pairs,
  tail,
  sampling_direction/speed,
  1.0,
  0.5/effective_half,
 );
}

// MOTIONBLUR_CHEAP gather: averages along the pixel's own velocity with no
// depth or neighbour velocity loads.
fn motionblur_gather_cheap(center:vec2<f32>,center_color:vec4<f32>,inv_size:vec2<f32>,sampling_direction:vec2<f32>,random_offset:f32,bounded:bool)->vec4<f32> {
 let speed=length(sampling_direction);
 if speed<1e-4 {
  return center_color;
 }
 let strata=motionblur_strata(sampling_direction,speed);
 var sum=vec3(0.0);
 for (var i=0;i<strata.pair_count;i+=1) {
  let pair_weight=select(1.0,strata.tail_weight,i==strata.tail_index);
  let offset=strata.step_dir*(f32(i)+pair_weight*random_offset);
  let pair_sum=motionblur_color(center+offset,inv_size,bounded)+motionblur_color(center-offset,inv_size,bounded);
  sum+=pair_weight*pair_sum;
 }
 return vec4(sum*strata.inv_weight_sum,center_color.a);
}

// Full depth- and spread-weighted gather, hoisting loop-invariant scale,
// step vector, inverse frame size and centre spread out of the pair loop.
fn motionblur_gather(center:vec2<f32>,center_color:vec4<f32>,frame:MotionFrame,inv_size:vec2<f32>,depth_last:vec2<u32>,sampling_direction:vec2<f32>,center_spread:f32,center_depth:f32,random_offset:f32,bounded:bool)->vec4<f32> {
 let speed=length(sampling_direction);
 if speed<1e-4 {
  return center_color;
 }
 let strata=motionblur_strata(sampling_direction,speed);
 var sum=vec4(0.0);
 for (var i=0;i<strata.pair_count;i+=1) {
  // The pair's share of the blur vector either side of the pixel: one
  // jittered sample in each of the half span's strata.
  let pair_weight=select(1.0,strata.tail_weight,i==strata.tail_index);
  let offset_length=f32(i)+pair_weight*random_offset;
  let offset=strata.step_dir*offset_length;
  let pos1=center+offset;
  let pos2=center-offset;
  let pixel1=vec2<i32>(floor(pos1));
  let pixel2=vec2<i32>(floor(pos2));
  let color1=motionblur_color(pos1,inv_size,bounded);
  let color2=motionblur_color(pos2,inv_size,bounded);
  let depth1=motionblur_lineardepth(pixel1,frame,depth_last);
  let velocity_magnitude1=length(motionblur_velocity(pixel1,frame));
  let depth2=motionblur_lineardepth(pixel2,frame,depth_last);
  let velocity_magnitude2=length(motionblur_velocity(pixel2,frame));
  // Blur radii: each velocity spreads half its length either side.
  // Depths compare relative to the nearer one (Guertin et al. 2014).
  var weight1=SampleWeight(center_depth,depth1,offset_length,center_spread,0.5*velocity_magnitude1,strata.pixel_to_sample_units_scale,1.0/min(center_depth,depth1));
  var weight2=SampleWeight(center_depth,depth2,offset_length,center_spread,0.5*velocity_magnitude2,strata.pixel_to_sample_units_scale,1.0/min(center_depth,depth2));
  let mirror=vec2<bool>(depth1>depth2,velocity_magnitude2>velocity_magnitude1);
  weight1=select(weight1,weight2,all(mirror));
  weight2=select(weight1,weight2,any(mirror));
  sum+=(pair_weight*weight1)*vec4(color1,1.0);
  sum+=(pair_weight*weight2)*vec4(color2,1.0);
 }
 sum*=strata.inv_weight_sum;
 return vec4(sum.rgb+(1.0-sum.w)*center_color.rgb,center_color.a);
}

@compute @workgroup_size(8,8,1)
fn motionblur(@builtin(global_invocation_id) DTid:vec3<u32>) {
 let pixel=DTid.xy;
 let frame_dim=textureDimensions(input);
 if any(pixel>=frame_dim) {
  return;
 }
 let center_color=finite_scene_color(textureLoad(input,pixel,0));
 // The workgroup's tile, which selects the variant for all of it.
 let tile=textureLoad(tiles,pixel/MOTIONBLUR_TILESIZE,0);
 // MOTIONBLUR_EARLYEXIT: no blur reaches a pixel beyond the centre's.
 if dot(tile.xy,tile.xy)<1.0 {
  textureStore(output,pixel,center_color);
  return;
 }
 let frame=motion_frame();
 let inv_size=1.0/vec2<f32>(frame_dim);
 let center=vec2<f32>(pixel)+0.5;
 let center_velocity=motionblur_velocity(vec2<i32>(pixel),frame);
 let random_offset=interleaved_gradient_noise(vec2<f32>(pixel),settings.frame);
 // MOTIONBLUR_CHEAP (workgroup-uniform): skips dither, neighbour tile and
 // depth loads altogether.
 if tile.z<1.0 {
  var blurred=motionblur_gather_cheap(center,center_color,inv_size,center_velocity,random_offset,false);
  if !all_finite(blurred) {
   blurred=motionblur_gather_cheap(center,center_color,inv_size,center_velocity,random_offset,true);
  }
  textureStore(output,pixel,blurred);
  return;
 }
 // Dither to reduce tile artifact.
 let neighborhood_tile=vec2<i32>(floor((vec2<f32>(pixel)+(dither(pixel)-0.5)*16.0)/f32(MOTIONBLUR_TILESIZE)));
 let tile_dim=vec2<i32>(textureDimensions(tiles));
 let neighborhood_velocity=textureLoad(tiles,clamp(neighborhood_tile,vec2(0),tile_dim-1),0).xy;
 let depth_last=textureDimensions(texture_depth)-1u;
 let center_spread=0.5*length(center_velocity);
 let center_depth=motionblur_lineardepth(vec2<i32>(pixel),frame,depth_last);
 // An infinite sample makes the result infinite, or NaN where its weight is
 // 0, and a NaN sample makes it NaN; only then is the gather repeated with
 // every sample bounded, so a finite frame costs one test a pixel. A NaN
 // sample, outside the scene colour contract, may stay NaN. An invocation
 // runs at most these two gathers of MOTIONBLUR_PAIRS pairs (AR-12): two
 // calls rather than a loop of gathers, whose bounding became a branch in
 // every sample and cost 0.4-0.7 ms at 1920x1080 on an Apple M5.
 var blurred=motionblur_gather(center,center_color,frame,inv_size,depth_last,neighborhood_velocity,center_spread,center_depth,random_offset,false);
 if !all_finite(blurred) {
  blurred=motionblur_gather(center,center_color,frame,inv_size,depth_last,neighborhood_velocity,center_spread,center_depth,random_offset,true);
 }
 textureStore(output,pixel,blurred);
}
