// Local exposure's passes (stages/post/local_exposure.rs), one compute pass
// of dispatches: the bilateral grid and cell means built from the image the
// tone map is about to read, the grid blurred along x, y and slice, the
// means blurred by a wide Gaussian along x and y, and the blurred means
// upsampled four times each way by a cubic B-spline. Patry (SIGGRAPH 2021
// Advances, slides 130-146) and Chen, Paris and Durand (SIGGRAPH 2007,
// sections 2.3 and 3); see local_exposure.wgsl.

// The build reads the image and the frame's 1x1 exposure multiplier and
// writes the grid's sums and the cells' mean V. The image is the completed
// scene with the frame's bloom, as the tone map reads it (tone_map.wgsl
// hdr_scene): mip 0 of bloom's chain through its tent, by the blend
// `bloom::BloomSettings` holds, 0 in a frame without bloom.
@group(0) @binding(0) var local_exposure_scene:texture_2d<f32>;
@group(0) @binding(1) var local_exposure_exposure:texture_2d<f32>;
@group(0) @binding(2) var local_exposure_grid_out:texture_storage_3d<rgba16float,write>;
@group(0) @binding(3) var local_exposure_mean_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(9) var local_exposure_bloom:texture_2d<f32>;
struct LocalExposureBloom {
 composite_blend:f32,
}
@group(0) @binding(10) var<uniform> local_exposure_bloom_settings:LocalExposureBloom;
// The grid blur reads one grid and writes the other.
@group(0) @binding(4) var local_exposure_grid_in:texture_3d<f32>;
@group(0) @binding(5) var local_exposure_grid_blurred:texture_storage_3d<rgba16float,write>;
// The Gaussian and the upsample read one 2D image and write another; the
// upsample filters it through an edge-clamping linear sampler, which the
// build filters the bloom through.
@group(0) @binding(6) var local_exposure_image_in:texture_2d<f32>;
@group(0) @binding(7) var local_exposure_image_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(8) var local_exposure_linear:sampler;

// The axis a blur pipeline runs along: 0 x, 1 y, 2 slice.
override LOCAL_EXPOSURE_AXIS:u32=0u;

// The build walks at most TILE_SIDE x TILE_SIDE texels of a cell, one
// budget for both axes: a cell of a scene 8192 texels on its longer side
// is 128 across, beyond any size WebGPU's default limits allow. A larger
// cell is walked at a uniform stride, so the walk never grows. It also
// keeps every per-slice sum within binary16 (at most 16384) and a lone
// texel's weight far above binary16's smallest normal after the blur.
const LOCAL_EXPOSURE_TILE_SIDE:u32=128u;
// Chen's five-tap kernel an axis: the binomial 1 4 6 4 1 / 16, a variance
// of one cell (one slice).
const LOCAL_EXPOSURE_GRID_TAPS:i32=5;
// The Gaussian of the cells' mean: Patry's radius of 13 cells, sigma a
// third of it, 27 taps.
const LOCAL_EXPOSURE_GAUSSIAN_RADIUS:i32=13;
const LOCAL_EXPOSURE_GAUSSIAN_SIGMA:f32=13./3.;
// Its weight at each distance from the centre, 0 to the radius:
// exp(-d² / (2 sigma²)), evaluated when the shader is compiled.
const LOCAL_EXPOSURE_GAUSSIAN_FALLOFF:f32=-1./(2.*LOCAL_EXPOSURE_GAUSSIAN_SIGMA*LOCAL_EXPOSURE_GAUSSIAN_SIGMA);
const LOCAL_EXPOSURE_GAUSSIAN_WEIGHTS=array<f32,LOCAL_EXPOSURE_GAUSSIAN_RADIUS+1>(
 exp(0.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(1.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),
 exp(4.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(9.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),
 exp(16.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(25.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),
 exp(36.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(49.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),
 exp(64.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(81.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),
 exp(100.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(121.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),
 exp(144.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF),exp(169.*LOCAL_EXPOSURE_GAUSSIAN_FALLOFF));
// The upsample's factor each way.
const LOCAL_EXPOSURE_UPSAMPLE:u32=4u;

// The build's workgroup: BUILD_THREADS invocations share a cell, each
// walking every BUILD_THREADS-th of its texels; their sums are added in a
// tree of BUILD_STEPS halvings (local_exposure.rs gives the measurements).
const LOCAL_EXPOSURE_BUILD_THREADS:u32=32u;
const LOCAL_EXPOSURE_BUILD_STEPS:u32=5u;
var<workgroup> local_exposure_partial_sums:array<vec2<f32>,LOCAL_EXPOSURE_BUILD_THREADS*LOCAL_EXPOSURE_SLICES>;
var<workgroup> local_exposure_partial_totals:array<f32,LOCAL_EXPOSURE_BUILD_THREADS>;

// One workgroup a cell: the cell's texels (every one, or a uniform stride
// of them past TILE_SIDE) each add V / RANGE and 1, weighted linearly
// between the two nearest slices and not at all in x or y (Patry, slide
// 136), to the cell's slice sums, which are stored undivided as (sum of
// w V / RANGE, sum of w). The cell's mean V is stored beside them. A cell
// is the texels from floor(i size / cells) to floor((i + 1) size / cells),
// at least one each way. The dispatch is one workgroup a cell exactly.
@compute @workgroup_size(LOCAL_EXPOSURE_BUILD_THREADS,1,1)
fn local_exposure_build(
 @builtin(workgroup_id) cell:vec3<u32>,
 @builtin(local_invocation_index) thread:u32,
) {
 let cells=textureDimensions(local_exposure_mean_out);
 let size=textureDimensions(local_exposure_scene);
 let start=cell.xy*size/cells;
 let extent=max((cell.xy+1u)*size/cells-start,vec2(1u));
 let stride=(extent+LOCAL_EXPOSURE_TILE_SIDE-1u)/LOCAL_EXPOSURE_TILE_SIDE;
 let steps=(extent+stride-1u)/stride;
 let count=steps.x*steps.y;
 let exposure=textureLoad(local_exposure_exposure,vec2(0),0).r;
 let blend=local_exposure_bloom_settings.composite_blend;
 var sums:array<vec2<f32>,LOCAL_EXPOSURE_SLICES>;
 var total=0.;
 // The thread's texels, every BUILD_THREADS-th of the cell's in row
 // order: texel k is step (k % steps.x, k / steps.x), walked by adding
 // the stride's own remainder and quotient, one division a thread
 // instead of one a texel.
 var step=vec2(thread%steps.x,thread/steps.x);
 let advance=vec2(LOCAL_EXPOSURE_BUILD_THREADS%steps.x,LOCAL_EXPOSURE_BUILD_THREADS/steps.x);
 // At most TILE_SIDE x TILE_SIDE texels a cell, shared by the threads.
 for (var i=0u;i<LOCAL_EXPOSURE_TILE_SIDE*LOCAL_EXPOSURE_TILE_SIDE/LOCAL_EXPOSURE_BUILD_THREADS;i++) {
  if step.y>=steps.y {
   break;
  }
  let p=start+step*stride;
  step+=advance;
  if step.x>=steps.x {
   step-=vec2(steps.x,0u);
   step.y+=1u;
  }
  var color=finite_scene_color(textureLoad(local_exposure_scene,p,0)).rgb;
  if blend>0. {
   let uv=(vec2<f32>(p)+.5)/vec2<f32>(size);
   color=mix(color,sample_input_3x3_tent(local_exposure_bloom,local_exposure_linear,uv),blend);
  }
  let v=local_exposure_v(max(color,vec3(0.))*exposure);
  let z=local_exposure_slice(v);
  let lower=min(u32(z),LOCAL_EXPOSURE_SLICES-2u);
  let upper_weight=z-f32(lower);
  sums[lower]+=(1.-upper_weight)*vec2(v/LOCAL_EXPOSURE_RANGE,1.);
  sums[lower+1u]+=upper_weight*vec2(v/LOCAL_EXPOSURE_RANGE,1.);
  total+=v;
 }
 for (var s=0u;s<LOCAL_EXPOSURE_SLICES;s++) {
  local_exposure_partial_sums[thread*LOCAL_EXPOSURE_SLICES+s]=sums[s];
 }
 local_exposure_partial_totals[thread]=total;
 workgroupBarrier();
 for (var level=0u;level<LOCAL_EXPOSURE_BUILD_STEPS;level++) {
  let partner=LOCAL_EXPOSURE_BUILD_THREADS>>(level+1u);
  if thread<partner {
   for (var s=0u;s<LOCAL_EXPOSURE_SLICES;s++) {
    local_exposure_partial_sums[thread*LOCAL_EXPOSURE_SLICES+s]+=
     local_exposure_partial_sums[(thread+partner)*LOCAL_EXPOSURE_SLICES+s];
   }
   local_exposure_partial_totals[thread]+=local_exposure_partial_totals[thread+partner];
  }
  workgroupBarrier();
 }
 if thread==0u {
  for (var s=0u;s<LOCAL_EXPOSURE_SLICES;s++) {
   textureStore(local_exposure_grid_out,vec3(cell.xy,s),vec4(local_exposure_partial_sums[s],0.,0.));
  }
  textureStore(local_exposure_mean_out,cell.xy,vec4(local_exposure_partial_totals[0]/f32(count),0.,0.,0.));
 }
}

// The unit step along LOCAL_EXPOSURE_AXIS.
fn local_exposure_axis()->vec3<i32> {
 return vec3(
  i32(LOCAL_EXPOSURE_AXIS==0u),
  i32(LOCAL_EXPOSURE_AXIS==1u),
  i32(LOCAL_EXPOSURE_AXIS==2u));
}

// One axis of the grid's blur: the binomial kernel, the frame's edges
// clamped in x and y. Past the end slices the grid holds nothing, since V
// is clamped within the range, so the slice blur takes no tap there
// (Chen's grid is zero where no texel lies) rather than repeating an end
// slice, which would weigh its texels 11/16 at their own slice where the
// kernel gives 6/16.
@compute @workgroup_size(8,8,1)
fn local_exposure_blur_grid(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=vec3<i32>(textureDimensions(local_exposure_grid_in));
 let p=vec3<i32>(id);
 if any(p>=size) {
  return;
 }
 let weights=array<f32,LOCAL_EXPOSURE_GRID_TAPS>(1.,4.,6.,4.,1.);
 var sum=vec4(0.);
 for (var t=0;t<LOCAL_EXPOSURE_GRID_TAPS;t++) {
  let q=p+(t-LOCAL_EXPOSURE_GRID_TAPS/2)*local_exposure_axis();
  if q.z<0||q.z>=size.z {
   continue;
  }
  sum+=weights[t]*textureLoad(local_exposure_grid_in,clamp(q,vec3(0),size-1),0);
 }
 textureStore(local_exposure_grid_blurred,id,sum/16.);
}

// One axis of the cells' mean's Gaussian, normalised, edges clamped.
@compute @workgroup_size(8,8,1)
fn local_exposure_gaussian(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=vec2<i32>(textureDimensions(local_exposure_image_in));
 let p=vec2<i32>(id.xy);
 if any(p>=size) {
  return;
 }
 let axis=local_exposure_axis().xy;
 var sum=0.;
 var weights=0.;
 for (var t=-LOCAL_EXPOSURE_GAUSSIAN_RADIUS;t<=LOCAL_EXPOSURE_GAUSSIAN_RADIUS;t++) {
  let w=LOCAL_EXPOSURE_GAUSSIAN_WEIGHTS[abs(t)];
  let q=clamp(p+t*axis,vec2(0),size-1);
  sum+=w*textureLoad(local_exposure_image_in,q,0).r;
  weights+=w;
 }
 textureStore(local_exposure_image_out,p,vec4(sum/weights,0.,0.,0.));
}

// The uniform cubic B-spline's weights at fraction f for the taps at
// -1, 0, 1 and 2.
fn local_exposure_spline(f:f32)->vec4<f32> {
 let g=1.-f;
 return vec4(
  g*g*g,
  3.*f*f*f-6.*f*f+4.,
  -3.*f*f*f+3.*f*f+3.*f+1.,
  f*f*f)/6.;
}

// The blurred means upsampled UPSAMPLE times each way by the cubic
// B-spline (Patry, slide 140) in four linear samples, as Godot b130438's
// texture2D_bicubic (servers/rendering/renderer_rd/shaders/effects/
// tonemap.glsl, MIT, src/LICENSE-godot.txt) upsamples its glow, after Sigg
// and Hadwiger (GPU Gems 2, chapter 20): along each axis, each pair of the
// spline's four taps is one linear sample between them at the offset that
// weighs them as the spline does (Godot's h0 and h1), scaled by their
// summed weight (g0 and g1). The sampler clamps to the edge, as the taps
// are clamped. Modified: translated to WGSL, the spline's weights taken
// once a pixel, and positions in texels of the means.
@compute @workgroup_size(8,8,1)
fn local_exposure_upsample(@builtin(global_invocation_id) id:vec3<u32>) {
 let out_size=textureDimensions(local_exposure_image_out);
 if any(id.xy>=out_size) {
  return;
 }
 let size=vec2<f32>(textureDimensions(local_exposure_image_in));
 let position=(vec2<f32>(id.xy)+.5)/f32(LOCAL_EXPOSURE_UPSAMPLE)-.5;
 let corner=floor(position);
 let wx=local_exposure_spline(position.x-corner.x);
 let wy=local_exposure_spline(position.y-corner.y);
 // Each over 1/6 at any fraction, so the offsets are finite.
 let g0=vec2(wx.x+wx.y,wy.x+wy.y);
 let g1=vec2(wx.z+wx.w,wy.z+wy.w);
 // The samples' positions as UV: texel centres lie at whole positions.
 let p0=(corner-.5+vec2(wx.y,wy.y)/g0)/size;
 let p1=(corner+1.5+vec2(wx.w,wy.w)/g1)/size;
 let s00=textureSampleLevel(local_exposure_image_in,local_exposure_linear,p0,0.).r;
 let s10=textureSampleLevel(local_exposure_image_in,local_exposure_linear,vec2(p1.x,p0.y),0.).r;
 let s01=textureSampleLevel(local_exposure_image_in,local_exposure_linear,vec2(p0.x,p1.y),0.).r;
 let s11=textureSampleLevel(local_exposure_image_in,local_exposure_linear,p1,0.).r;
 let sum=g0.y*(g0.x*s00+g1.x*s10)+g1.y*(g0.x*s01+g1.x*s11);
 textureStore(local_exposure_image_out,id.xy,vec4(sum,0.,0.,0.));
}
