// Auto exposure, metered at the render size before antialiasing, since FSR
// reads the result (stages/exposure.rs). Ports Bevy 9d12036
// crates/bevy_post_process/src/auto_exposure/auto_exposure.wesl
// (color_to_bin, metering_weight, compute_histogram, compute_average), MIT OR
// Apache-2.0 (src/LICENSE-bevy.txt). Changes: luminance is the shared Rec. 709
// `luminance` of the frame after the authored stops (Bevy's camera exposure);
// the near-black bin positions the percentile window but is excluded from
// the average (Wicked Engine's luminancePass2CS.hlsl; D-46); a NaN luminance
// counts in that bin (Bevy's comparison passes it on to `log2`); the average
// takes each of the 62 in-range bins at its midpoint and the top bin at the
// range's top (Bevy divides bin indices by 63, compressing the average toward
// mid-range by up to an eighth of a stop at the ends); only the first 64
// invocations add a workgroup's nonzero bins to the histogram (Bevy indexes
// its 64 bins with all 256); the compensation curve is linear between
// authored points instead of a 256-texel lookup; a history reset sets the
// correction to its target; the adaptation step stops at the remaining
// delta, so a long frame lands on the target where Bevy and Godot overshoot;
// the result is also written as the frame's exposure multiplier, which the
// tone map and FSR read.
// The most points a compensation curve has (CompensationCurve::MAX_POINTS).
const EXPOSURE_COMPENSATION_POINTS:u32=8u;
// Exactly the histogram's 64 bins; no data can extend either histogram walk.
const EXPOSURE_HISTOGRAM_BINS:u32=64u;
// Compile-time tile steps and workgroup histogram bank count (AR-12): each
// 16x16 workgroup covers a 64x64 pixel tile with 8 banked shared histograms
// (512 u32 atomics = 2,048 B) to eliminate LDS atomic contention.
const HISTOGRAM_TILE_STEPS:u32=4u;
const HISTOGRAM_BANKS:u32=8u;
struct AutoExposure {
 min_log_lum:f32,
 inv_log_lum_range:f32,
 log_lum_range:f32,
 low_percent:f32,
 high_percent:f32,
 speed_up:f32,
 speed_down:f32,
 exponential_transition_distance:f32,
 correction_min:f32,
 correction_max:f32,
 // Bevy's `globals.delta_time`: the frame's seconds.
 delta_time:f32,
 // `Exposure::stops`, applied before metering and added to the correction.
 stops:f32,
 // Nonzero when history restarts: the correction takes its target.
 reset:u32,
 compensation_points:u32,
 // exp2(stops) and exp2(min_log_lum): the two powers every metered pixel
 // took, once a frame (AutoExposureUniform::new, D-175).
 stops_scale:f32,
 min_lum:f32,
 // The compensation curve's points, two per vector: log2 luminance, stops.
 compensation:array<vec4<f32>,EXPOSURE_COMPENSATION_POINTS/2u>,
}
@group(0) @binding(0) var<uniform> settings:AutoExposure;
@group(0) @binding(1) var tex_color:texture_2d<f32>;
@group(0) @binding(2) var tex_mask:texture_2d<f32>;
@group(0) @binding(3) var<storage,read_write> histogram:array<atomic<u32>,64>;
// Bevy's `exposure`: the adapted correction in stops.
@group(0) @binding(4) var<storage,read_write> correction:f32;
// The frame's exposure multiplier.
@group(0) @binding(5) var exposure:texture_storage_2d<r32float,write>;
var<workgroup> histogram_shared:array<atomic<u32>,512>;
// The histogram bin of a colour.
fn color_to_bin(hdr:vec3<f32>)->u32 {
 let lum=luminance(hdr)*settings.stops_scale;
 // Negated, so a NaN luminance also takes the near-black bin.
 if !(lum>=settings.min_lum) {
  return 0u;
 }
 // Log2 luminance in [0, 1] over the histogram's range.
 let log_lum=saturate((log2(lum)-settings.min_log_lum)*settings.inv_log_lum_range);
 // Bins 1 to 63; the epsilon check above takes bin 0.
 return u32(log_lum*62.+1.);
}
// The metering mask's weight at `coords`, in 16 levels: at most
// 2^32 / 16 = 16384^2 weighted pixels sum without overflow.
fn metering_weight(coords:vec2<f32>)->u32 {
 let pos=vec2<i32>(coords*vec2<f32>(textureDimensions(tex_mask)));
 let mask=textureLoad(tex_mask,pos,0).r;
 return u32(mask*16.);
}
@compute @workgroup_size(16,16,1)
fn compute_histogram(
 @builtin(workgroup_id) workgroup_id:vec3<u32>,
 @builtin(local_invocation_id) local_invocation_id:vec3<u32>,
 @builtin(local_invocation_index) local_invocation_index:u32,
) {
 atomicStore(&histogram_shared[local_invocation_index],0u);
 atomicStore(&histogram_shared[local_invocation_index+256u],0u);
 workgroupBarrier();
 let base=workgroup_id.xy*64u+local_invocation_id.xy;
 let dim=textureDimensions(tex_color);
 let dim_f=vec2<f32>(dim);
 let bank_offset=(local_invocation_index&7u)*EXPOSURE_HISTOGRAM_BINS;
 var run_bin=0u;
 var run_weight=0u;
 for(var dy=0u;dy<HISTOGRAM_TILE_STEPS;dy++) {
  let coord_y=base.y+dy*16u;
  if coord_y<dim.y {
   let v=f32(coord_y)/dim_f.y;
   for(var dx=0u;dx<HISTOGRAM_TILE_STEPS;dx++) {
    let coord_x=base.x+dx*16u;
    if coord_x<dim.x {
     let weight=metering_weight(vec2<f32>(f32(coord_x)/dim_f.x,v));
     if weight>0u {
      let col=textureLoad(tex_color,vec2<i32>(i32(coord_x),i32(coord_y)),0).rgb;
      let bin=color_to_bin(col);
      if run_weight==0u {
       run_bin=bin;
       run_weight=weight;
      } else if bin==run_bin {
       run_weight+=weight;
      } else {
       atomicAdd(&histogram_shared[bank_offset+run_bin],run_weight);
       run_bin=bin;
       run_weight=weight;
      }
     }
    }
   }
  }
 }
 if run_weight>0u {
  atomicAdd(&histogram_shared[bank_offset+run_bin],run_weight);
 }
 workgroupBarrier();
 // The global histogram is cleared by compute_average.
 if local_invocation_index<EXPOSURE_HISTOGRAM_BINS {
  var total=0u;
  for(var bank=0u;bank<HISTOGRAM_BANKS;bank++) {
   total+=atomicLoad(&histogram_shared[bank*EXPOSURE_HISTOGRAM_BINS+local_invocation_index]);
  }
  if total>0u {
   atomicAdd(&histogram[local_invocation_index],total);
  }
 }
}
// Point `index` of the compensation curve.
fn compensation_point(index:u32)->vec2<f32> {
 let pair=settings.compensation[index/2u];
 return select(pair.xy,pair.zw,index%2u==1u);
}
// The compensation in stops for an average log2 luminance: linear between
// the points, constant beyond the ends, none without points.
fn compensation(log_lum:f32)->f32 {
 if settings.compensation_points==0u {
  return 0.;
 }
 var previous=compensation_point(0u);
 if log_lum<=previous.x {
  return previous.y;
 }
 // At most the curve's points, so the loop ends whatever the count says.
 let points=min(settings.compensation_points,EXPOSURE_COMPENSATION_POINTS);
 for(var index=1u;index<points;index++) {
  let point=compensation_point(index);
  if log_lum<=point.x {
   return mix(previous.y,point.y,(log_lum-previous.x)/(point.x-previous.x));
  }
  previous=point;
 }
 return previous.y;
}
@compute @workgroup_size(1,1,1)
fn compute_average() {
 // The cumulative histogram, clearing the bins for the next frame.
 var histogram_sum=0u;
 for(var i=0u;i<EXPOSURE_HISTOGRAM_BINS;i+=1u) {
  histogram_sum+=atomicLoad(&histogram[i]);
  atomicStore(&histogram_shared[i],histogram_sum);
  atomicStore(&histogram[i],0u);
 }
 let first_index=u32(f32(histogram_sum)*settings.low_percent);
 let last_index=u32(f32(histogram_sum)*settings.high_percent);
 var count=0u;
 var sum=0.;
 // Near-black samples position the window but never enter its average.
 var previous=clamp(atomicLoad(&histogram_shared[0]),first_index,last_index);
 for(var i=1u;i<EXPOSURE_HISTOGRAM_BINS;i+=1u) {
  // The bin's samples between the filtered ends.
  let cumulative=clamp(atomicLoad(&histogram_shared[i]),first_index,last_index);
  let bin_count=cumulative-previous;
  previous=cumulative;
  // Bin i of 1 to 62 holds [(i - 1) / 62, i / 62) of the range
  // (color_to_bin) and counts as its midpoint; bin 63 holds what saturated
  // to the range's top.
  let bin_position=select((f32(i)-0.5)/62.,1.,i==63u);
  sum+=f32(bin_count)*bin_position;
  count+=bin_count;
 }
 var avg_lum=settings.min_log_lum;
 if count>0u {
  avg_lum=sum/f32(count)*settings.log_lum_range+settings.min_log_lum;
 }
 // The correction that brings the average to the compensation's stops.
 let target_exposure=compensation(avg_lum)-avg_lum;
 if settings.reset!=0u {
  correction=target_exposure;
 } else {
  // Bevy's step, ending on the target: within the transition distance
  // Bevy (and Godot's `exposure_adjust`) scale the remaining delta by
  // speed × time unclamped, which overshoots once a frame lasts longer than
  // distance / speed (a hitch) and oscillates below that frame rate. The
  // factor stops at 1 instead, so the step stops at the delta (and an
  // unbounded frame time takes the whole delta, never 0 × ∞).
  let delta=target_exposure-correction;
  if target_exposure>correction {
   let speed_down=settings.speed_down*settings.delta_time;
   let exp_down=speed_down/settings.exponential_transition_distance;
   correction=correction+min(speed_down,delta*min(exp_down,1.));
  } else {
   let speed_up=settings.speed_up*settings.delta_time;
   let exp_up=speed_up/settings.exponential_transition_distance;
   correction=correction+max(-speed_up,delta*min(exp_up,1.));
  }
 }
 correction=clamp(correction,settings.correction_min,settings.correction_max);
 textureStore(exposure,vec2(0),vec4(exp2(settings.stops+correction),0.,0.,0.));
}
