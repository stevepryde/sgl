// Bloom. Ports Bevy 9d12036 crates/bevy_post_process/src/bloom/bloom.wesl
// (sample_input_13_tap at uniform scale, sample_input_3x3_tent,
// downsample_first, downsample, upsample), MIT OR Apache-2.0
// (src/LICENSE-bevy.txt): its energy-conserving form, without the threshold
// prefilter, over the whole target. References: Jimenez, "Next Generation
// Post Processing in Call of Duty: Advanced Warfare" (SIGGRAPH 2014), and
// LearnOpenGL's "Physically Based Bloom". Changes: the input is a
// parameter, sampled at level 0; luminance is the shared Rec. 709
// `luminance`; the first downsample's Karis average is a weighted average,
// the blocks by their weights over the weights' sum, each weight Karis's of
// its block's mean (karis_block, D-113), where Bevy weighs each block's
// share of the filter and divides by nothing, so a bright frame lost its
// light; its weights and the first downsample's floor take the scene in
// the frame's exposed light, the exposure the tone map applies
// (`exposure`), where Bevy's take the light its camera has exposed; the
// first downsample writes no more than the chain's formats hold
// (BLOOM_MAX); the last upsample is `composite`, which mixes the completed
// scene with it into a new target by `bloom_settings.composite_blend`
// instead of blending into the scene in place; the completed scene is read
// within the bound the passes after composition read it within
// (bounded_filter and finite_filtered, shading/scene_color_filter.wgsl),
// where a texel of +infinity would make the Karis average NaN and the
// composite infinite.

// The frame's exposure multiplier (`stages::exposure`), which the first
// downsample alone reads.
@group(1) @binding(0) var exposure:texture_2d<f32>;
// The first downsample's floor, in exposed light (Bevy's).
const BLOOM_FLOOR:f32=.0001;
// The most the first downsample writes: Rg11b10Ufloat's largest finite blue,
// (1 + 31/32) × 2^15, the least of the chain formats' ranges, so the chain
// is finite on a backend that rounds a write past a format's range to
// infinity (#464), which an upsample's blend would make NaN.
const BLOOM_MAX:f32=64512.;
// The exposures the first downsample takes the frame's within: outside
// them the floor is past the chain's range either way, and a frame so
// exposed shows nothing but black or white. Within them the weights and
// the floor are finite and positive.
const BLOOM_EXPOSURE_MIN:f32=BLOOM_FLOOR/BLOOM_MAX;
const BLOOM_EXPOSURE_MAX:f32=BLOOM_MAX/BLOOM_FLOOR;
// A block of the first downsample, the sum of its four samples, as its mean
// by Karis's weight ("Tone mapping", Graphic Rants, 2013), 1 / (1 + luma)
// of the mean's luminance in exposed light, with the weight in w. Blocks
// summed by the filter's weights and divided by their w are Karis's
// weighted average, as Filament ef1a133 normalises its own
// (bloomDownsample2x.mat): a block far brighter than the others counts for
// little, and equal blocks give themselves.
fn karis_block(sum:vec3<f32>,exposed:f32)->vec4<f32> {
 let mean=sum*.25;
 return vec4(mean,1.)/(1.+max(luminance(mean),0.)*exposed);
}
// A tap of sample_input_13_tap: `sampled`, the linear sampler's filter at
// `uv`, `offset` texels across; or, where `bounded`, the same filter
// through bounded_filter (shading/scene_color_filter.wgsl).
fn bloom_tap(input_texture:texture_2d<f32>,sampled:vec4<f32>,uv:vec2<f32>,offset:vec2<i32>,bounded:bool)->vec3<f32> {
 if bounded {
  return bounded_filter(input_texture,uv,offset).rgb;
 }
 return sampled.rgb;
}
// [COD] slide 153, each tap bounded where `bounded`; where
// `first_downsample`, with the Karis average (slide 168) at the exposure
// `exposed`, which no other downsample reads.
fn sample_input_13_tap(input_texture:texture_2d<f32>,uv:vec2<f32>,first_downsample:bool,exposed:f32,bounded:bool)->vec3<f32> {
 let a=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(-2,2)),uv,vec2<i32>(-2,2),bounded);
 let b=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(0,2)),uv,vec2<i32>(0,2),bounded);
 let c=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(2,2)),uv,vec2<i32>(2,2),bounded);
 let d=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(-2,0)),uv,vec2<i32>(-2,0),bounded);
 let e=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.),uv,vec2(0),bounded);
 let f=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(2,0)),uv,vec2<i32>(2,0),bounded);
 let g=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(-2,-2)),uv,vec2<i32>(-2,-2),bounded);
 let h=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(0,-2)),uv,vec2<i32>(0,-2),bounded);
 let i=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(2,-2)),uv,vec2<i32>(2,-2),bounded);
 let j=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(-1,1)),uv,vec2<i32>(-1,1),bounded);
 let k=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(1,1)),uv,vec2<i32>(1,1),bounded);
 let l=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(-1,-1)),uv,vec2<i32>(-1,-1),bounded);
 let m=bloom_tap(input_texture,textureSampleLevel(input_texture,linear_sampler,uv,0.,vec2<i32>(1,-1)),uv,vec2<i32>(1,-1),bounded);
 if first_downsample {
  // A weighted average of the groups against fireflies.
  let group0=karis_block(a+b+d+e,exposed);
  let group1=karis_block(b+c+e+f,exposed);
  let group2=karis_block(d+e+g+h,exposed);
  let group3=karis_block(e+f+h+i,exposed);
  let group4=karis_block(j+k+l+m,exposed);
  let average=(group0+group1+group2+group3)*.125+group4*.5;
  return average.rgb/average.w;
 }
 var sample=(a+c+g+i)*.03125;
 sample+=(b+d+f+h)*.0625;
 sample+=(e+j+k+l+m)*.125;
 return sample;
}
// [COD] slide 162.
fn sample_input_3x3_tent(input_texture:texture_2d<f32>,uv:vec2<f32>)->vec3<f32> {
 let frag_size=1./vec2<f32>(textureDimensions(input_texture));
 let x=frag_size.x;
 let y=frag_size.y;
 let a=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x-x,uv.y+y),0.).rgb;
 let b=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x,uv.y+y),0.).rgb;
 let c=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x+x,uv.y+y),0.).rgb;
 let d=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x-x,uv.y),0.).rgb;
 let e=textureSampleLevel(input_texture,linear_sampler,uv,0.).rgb;
 let f=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x+x,uv.y),0.).rgb;
 let g=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x-x,uv.y-y),0.).rgb;
 let h=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x,uv.y-y),0.).rgb;
 let i=textureSampleLevel(input_texture,linear_sampler,vec2(uv.x+x,uv.y-y),0.).rgb;
 var sample=e*.25;
 sample+=(b+d+f+h)*.125;
 sample+=(a+c+g+i)*.0625;
 return sample;
}
// The completed scene into mip 0.
@fragment fn downsample_first(i:Output)->@location(0) vec4<f32> {
 let exposed=clamp(textureLoad(exposure,vec2(0),0).r,BLOOM_EXPOSURE_MIN,BLOOM_EXPOSURE_MAX);
 var sample=sample_input_13_tap(scene,i.uv,true,exposed,false);
 // Only an infinite or NaN texel under a tap makes it non-finite (the Karis
 // average of infinity is NaN); then every tap is taken again bounded, so a
 // finite scene costs one test a pixel. A NaN texel, outside the scene
 // colour contract (shading/scene_color.wgsl), may stay NaN.
 if !all_finite(vec4(sample,1.)) {
  sample=sample_input_13_tap(scene,i.uv,true,exposed,true);
 }
 // The floor, in exposed light, keeps zeros from spreading black boxes
 // through the chain, and the most its formats hold keeps it finite.
 sample=min(max(sample,vec3(BLOOM_FLOOR/exposed)),vec3(BLOOM_MAX));
 return vec4(sample,1.);
}
// Mip n - 1 into mip n.
@fragment fn downsample(i:Output)->@location(0) vec4<f32> {
 return vec4(sample_input_13_tap(scene,i.uv,false,0.,false),1.);
}
// Mip n into mip n - 1, blended by the pass's constant.
@fragment fn upsample(i:Output)->@location(0) vec4<f32> {
 return vec4(sample_input_3x3_tent(scene,i.uv),1.);
}
// Mip 0 upsampled and mixed into the completed scene.
@fragment fn composite(i:Output)->@location(0) vec4<f32> {
 let completed=finite_filtered(scene,textureSampleLevel(scene,linear_sampler,i.uv,0.),i.uv,vec2(0));
 let bloomed=sample_input_3x3_tent(bloom,i.uv);
 return vec4(mix(completed.rgb,bloomed,bloom_settings.composite_blend),completed.a);
}
