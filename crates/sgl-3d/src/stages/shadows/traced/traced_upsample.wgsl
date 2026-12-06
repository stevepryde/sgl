// The ray-traced shadow stage's upsample (the architecture's Ray-traced
// shadows): each slot's denoised visibility from the tracing resolution to
// the render size's shadow mask, slot s in channel s % 4 of layer s / 4
// (shadow_mask_slots.wgsl). Group 0 is the pass's own.
//
// Ports Wicked Engine 2ff1d9e's rtshadow_upsampleCS.hlsl 35–55 (MIT,
// src/LICENSE-wicked.txt): the four tracing texels about the pixel,
// bilinearly weighted and each weighted again by how close its linear
// depth is to the pixel's (1 less twice the difference in metres, at least
// 0.001, traced_closeness), normalised. Changed at the port boundary:
// SGL3D's tracing texel q holds, over a turn of frames, the mean of its
// block's pixels of its surface, whose rays it casts in turn
// (traced_trace.wgsl traced_block_turn), so it stands at its block's
// centre, 2q + 0.5 in pixels, where Wicked's trace samples, between pixels
// 2q and 2q + 1: pixel p's taps are the texels about (p − 0.5) / 2,
// (p + 1) / 2 − 1 and the next, at a fraction of 3/4 for an even p and 1/4
// for an odd one, the fraction Wicked takes; Wicked's taps (p / 2 and the
// next) and its top row (its gather order's x reversed) do not agree with
// it. Only the taps that hold a receiver are weighed, and a pixel
// with none about it takes 1 in every slot, the trace's rule for a pixel it
// casts no ray from (traced_visible), where Wicked weighs every tap, at
// least 0.001, and so carries what a sky texel holds (never written there,
// as its trace returns early; SGL3D's trace writes 0) onto a lit pixel
// whose taps are all sky: a thin lit feature at an odd pixel against the
// sky or an unlit surface read as fully shadowed (#771). Every layer with a
// slot that holds a light is written, four slots at once, where Wicked
// writes the lights of the pixel's tile; the lighting pass reads only the
// slots that hold a light. A pixel none of whose weighed taps is its
// surface (each at the least weight, or none holding a receiver), which
// its footprint does not represent, as where its block's texel stands for
// a thin feature in front of it or it shows a far surface through a slit
// one pixel wide, is weighed instead from the 3×3 texels about its block
// that are its surface, by the same closeness and by the bilinear tent
// widened to the search's reach of their pixels' distance from it, so the
// pixels behind a feature one pixel wide take the blocks beside it, where
// Wicked's four taps blend the feature's in at the least weight; where
// none is either, it keeps the four taps' answer.
// True when only word 0 (slots 0..3) holds a light: reads and unpacks a
// single contiguous u32 word per half-resolution texel and stores layer 0.
override upsample_single_layer:bool=false;
// The denoiser's result, planar layout: word w at `w * reduced_pixels + y * reduced_x + x`.
@group(0) @binding(0) var<storage,read> upsample_visibility:array<u32>;
@group(0) @binding(1) var upsample_half_depth:texture_2d<f32>;
@group(0) @binding(2) var upsample_depth:texture_depth_2d;
@group(0) @binding(3) var<uniform> traced:TracedParams;
@group(0) @binding(4) var upsample_mask:texture_storage_2d_array<rgba8unorm,write>;
@group(0) @binding(5) var<uniform> shadow_mask_slots:ShadowMaskSlots;
// The trace's packed half-resolution normal records, whose top two bits
// record the pixel each texel stands for (traced_texel_pixel).
@group(0) @binding(6) var upsample_normal:texture_2d<f32>;

// The taps: (0,0), (1,0), (0,1), (1,1) from texel (p + 1) / 2 - 1.
const UPSAMPLE_TAPS:u32=4u;
// The search: the 3×3 texels about texel p / 2, nine taps, a fixed count
// no texel's contents change (AR-12).
const UPSAMPLE_SEARCH_TAPS:u32=9u;
// The search's tent: weight falls to zero this many full-resolution
// pixels from the pixel, twice the four taps' (one tracing texel), so the
// farthest of the search's pixels, three away, keeps a quarter.
const UPSAMPLE_SEARCH_REACH:f32=4.;
// An 8×8 full-resolution workgroup accesses a 6×6 half-resolution
// neighborhood `[4*gid - 1 ..= 4*gid + 4]` for both the 4-tap bilateral
// filter and the 3×3 fallback search.
const UPSAMPLE_TILE_SIDE:u32=6u;
const UPSAMPLE_TILE_TEXELS:u32=UPSAMPLE_TILE_SIDE*UPSAMPLE_TILE_SIDE;

var<workgroup> upsample_shared_depth:array<f32,UPSAMPLE_TILE_TEXELS>;
var<workgroup> upsample_shared_vis0:array<u32,UPSAMPLE_TILE_TEXELS>;
var<workgroup> upsample_shared_vis123:array<vec3<u32>,UPSAMPLE_TILE_TEXELS>;

// Every active layer of the mask at `pixel` lit, 1 in every slot.
fn upsample_store_lit(pixel:vec2<u32>) {
 if upsample_single_layer {
  textureStore(upsample_mask,pixel,0u,vec4(1.));
  return;
 }
 let word_mask=traced.active_words;
 for (var layer=0u;layer<SHADOW_MASK_LAYERS;layer++) {
  if (word_mask&(1u<<layer))!=0u {
   textureStore(upsample_mask,pixel,layer,vec4(1.));
  }
 }
}

@compute @workgroup_size(8,8) fn traced_shadow_upsample(
 @builtin(global_invocation_id) id:vec3<u32>,
 @builtin(workgroup_id) gid:vec3<u32>,
 @builtin(local_invocation_id) lid:vec3<u32>,
 @builtin(local_invocation_index) lane:u32,
) {
 let reduced=vec2<u32>(traced.reduced.xy);
 let group_base=vec2<i32>(gid.xy)*4-1;
 if lane<UPSAMPLE_TILE_TEXELS {
  let lx=lane%UPSAMPLE_TILE_SIDE;
  let ly=lane/UPSAMPLE_TILE_SIDE;
  let texel=vec2<u32>(clamp(group_base+vec2<i32>(i32(lx),i32(ly)),vec2(0),vec2<i32>(reduced)-1));
  let flat=texel.y*reduced.x+texel.x;
  upsample_shared_depth[lane]=textureLoad(upsample_half_depth,texel,0).x;
  upsample_shared_vis0[lane]=upsample_visibility[flat];
  if !upsample_single_layer {
   let stride=reduced.x*reduced.y;
   let word_mask=traced.active_words;
   var v1=0u;
   var v2=0u;
   var v3=0u;
   if (word_mask&2u)!=0u {
    v1=upsample_visibility[stride+flat];
   }
   if (word_mask&4u)!=0u {
    v2=upsample_visibility[2u*stride+flat];
   }
   if (word_mask&8u)!=0u {
    v3=upsample_visibility[3u*stride+flat];
   }
   upsample_shared_vis123[lane]=vec3(v1,v2,v3);
  }
 }
 workgroupBarrier();

 let full=vec2<u32>(traced.full.xy);
 if any(id.xy>=full) {
  return;
 }
 let z=textureLoad(upsample_depth,id.xy,0);
 if z<=0. {
  upsample_store_lit(id.xy);
  return;
 }
 let depth=traced_depth_to_linear(id.xy,z);
 let block=id.xy/2u;
 // Texel q stands at its block's centre, 2q + 0.5 in pixels, so pixel p
 // lies (p - 0.5) / 2 texels across: local_base = (lid + 1) / 2 indexes
 // directly into the 6×6 shared tile.
 let local_base=(lid.xy+1u)/2u;
 let fraction=select(vec2(.75),vec2(.25),(id.xy&vec2(1u))==vec2(1u));
 let search_center=lid.xy/2u+1u;

 if upsample_single_layer {
  let row0=local_base.y*UPSAMPLE_TILE_SIDE+local_base.x;
  let row1=row0+UPSAMPLE_TILE_SIDE;
  let d00=upsample_shared_depth[row0];
  let d10=upsample_shared_depth[row0+1u];
  let d01=upsample_shared_depth[row1];
  let d11=upsample_shared_depth[row1+1u];
  let v00=upsample_shared_vis0[row0];
  let v10=upsample_shared_vis0[row0+1u];
  let v01=upsample_shared_vis0[row1];
  let v11=upsample_shared_vis0[row1+1u];
  let c00=traced_closeness(d00,depth);
  let c10=traced_closeness(d10,depth);
  let c01=traced_closeness(d01,depth);
  let c11=traced_closeness(d11,depth);
  let r00=traced_holds_receiver(d00);
  let r10=traced_holds_receiver(d10);
  let r01=traced_holds_receiver(d01);
  let r11=traced_holds_receiver(d11);
  let represented=(r00 && c00>TRACED_LEAST_WEIGHT)
   || (r10 && c10>TRACED_LEAST_WEIGHT)
   || (r01 && c01>TRACED_LEAST_WEIGHT)
   || (r11 && c11>TRACED_LEAST_WEIGHT);
  // When all four half-res taps share identical visibility and at least one
  // represents this surface, the normalized weighted mean equals that value.
  if represented && v00==v10 && v00==v01 && v00==v11 {
   textureStore(upsample_mask,id.xy,0u,traced_unpack(v00));
   return;
  }
  let inv_f=1.-fraction;
  let w00=select(0.,inv_f.x*inv_f.y*c00,r00);
  let w10=select(0.,fraction.x*inv_f.y*c10,r10);
  let w01=select(0.,inv_f.x*fraction.y*c01,r01);
  let w11=select(0.,fraction.x*fraction.y*c11,r11);
  var sum=traced_unpack(v00)*w00+traced_unpack(v10)*w10+traced_unpack(v01)*w01+traced_unpack(v11)*w11;
  var total=w00+w10+w01+w11;
  if !represented {
   var found=vec4<f32>(0.);
   var found_total=0.;
   let pixel=vec2<f32>(id.xy);
   for (var tap=0u;tap<UPSAMPLE_SEARCH_TAPS;tap++) {
    let off=vec2(i32(tap%3u)-1,i32(tap/3u)-1);
    let near=vec2<i32>(block)+off;
    if any(near<vec2(0)) || any(near>=vec2<i32>(reduced)) {
     continue;
    }
    let lpos=vec2<u32>(vec2<i32>(search_center)+off);
    let lidx=lpos.y*UPSAMPLE_TILE_SIDE+lpos.x;
    let tap_depth=upsample_shared_depth[lidx];
    let closeness=traced_closeness(tap_depth,depth);
    if !traced_holds_receiver(tap_depth) || closeness<=TRACED_LEAST_WEIGHT {
     continue;
    }
    let texel=vec2<u32>(near);
    let away=abs(vec2<f32>(traced_texel_pixel(texel,textureLoad(upsample_normal,texel,0)))-pixel);
    let tent=saturate(1.-away/UPSAMPLE_SEARCH_REACH);
    let weight=tent.x*tent.y*closeness;
    found+=traced_unpack(upsample_shared_vis0[lidx])*weight;
    found_total+=weight;
   }
   if found_total>0. {
    sum=found;
    total=found_total;
   }
  }
  if total<=0. {
   textureStore(upsample_mask,id.xy,0u,vec4(1.));
   return;
  }
  textureStore(upsample_mask,id.xy,0u,sum/total);
  return;
 }

 // Multi-layer path (2..4 active words).
 let word_mask=traced.active_words;
 var s0=vec4<f32>(0.);
 var s1=vec4<f32>(0.);
 var s2=vec4<f32>(0.);
 var s3=vec4<f32>(0.);
 var total=0.;
 var represented=false;
 for (var tap=0u;tap<UPSAMPLE_TAPS;tap++) {
  let dx=tap&1u;
  let dy=tap>>1u;
  let lidx=(local_base.y+dy)*UPSAMPLE_TILE_SIDE+(local_base.x+dx);
  let along=select(1.-fraction,fraction,vec2(dx,dy)==vec2(1u));
  let tap_depth=upsample_shared_depth[lidx];
  let closeness=traced_closeness(tap_depth,depth);
  let weight=select(0.,along.x*along.y*closeness,traced_holds_receiver(tap_depth));
  if (word_mask&1u)!=0u {
   s0+=traced_unpack(upsample_shared_vis0[lidx])*weight;
  }
  let v123=upsample_shared_vis123[lidx];
  if (word_mask&2u)!=0u {
   s1+=traced_unpack(v123.x)*weight;
  }
  if (word_mask&4u)!=0u {
   s2+=traced_unpack(v123.y)*weight;
  }
  if (word_mask&8u)!=0u {
   s3+=traced_unpack(v123.z)*weight;
  }
  total+=weight;
  represented|=weight>0. && closeness>TRACED_LEAST_WEIGHT;
 }
 if !represented {
  var f0=vec4<f32>(0.);
  var f1=vec4<f32>(0.);
  var f2=vec4<f32>(0.);
  var f3=vec4<f32>(0.);
  var found_total=0.;
  let pixel=vec2<f32>(id.xy);
  for (var tap=0u;tap<UPSAMPLE_SEARCH_TAPS;tap++) {
   let off=vec2(i32(tap%3u)-1,i32(tap/3u)-1);
   let near=vec2<i32>(block)+off;
   if any(near<vec2(0)) || any(near>=vec2<i32>(reduced)) {
    continue;
   }
   let lpos=vec2<u32>(vec2<i32>(search_center)+off);
   let lidx=lpos.y*UPSAMPLE_TILE_SIDE+lpos.x;
   let tap_depth=upsample_shared_depth[lidx];
   let closeness=traced_closeness(tap_depth,depth);
   if !traced_holds_receiver(tap_depth) || closeness<=TRACED_LEAST_WEIGHT {
    continue;
   }
   let texel=vec2<u32>(near);
   let away=abs(vec2<f32>(traced_texel_pixel(texel,textureLoad(upsample_normal,texel,0)))-pixel);
   let tent=saturate(1.-away/UPSAMPLE_SEARCH_REACH);
   let weight=tent.x*tent.y*closeness;
   if (word_mask&1u)!=0u {
    f0+=traced_unpack(upsample_shared_vis0[lidx])*weight;
   }
   let v123=upsample_shared_vis123[lidx];
   if (word_mask&2u)!=0u {
    f1+=traced_unpack(v123.x)*weight;
   }
   if (word_mask&4u)!=0u {
    f2+=traced_unpack(v123.y)*weight;
   }
   if (word_mask&8u)!=0u {
    f3+=traced_unpack(v123.z)*weight;
   }
   found_total+=weight;
  }
  if found_total>0. {
   s0=f0;
   s1=f1;
   s2=f2;
   s3=f3;
   total=found_total;
  }
 }
 if total<=0. {
  upsample_store_lit(id.xy);
  return;
 }
 if (word_mask&1u)!=0u {
  textureStore(upsample_mask,id.xy,0u,s0/total);
 }
 if (word_mask&2u)!=0u {
  textureStore(upsample_mask,id.xy,1u,s1/total);
 }
 if (word_mask&4u)!=0u {
  textureStore(upsample_mask,id.xy,2u,s2/total);
 }
 if (word_mask&8u)!=0u {
  textureStore(upsample_mask,id.xy,3u,s3/total);
 }
}
