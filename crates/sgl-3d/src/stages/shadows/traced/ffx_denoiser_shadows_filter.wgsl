// Ports AMD FidelityFX Denoiser d7dfecbabe7b9523b14e7b067216e06b86e8d189,
// ffx-shadows-dnsr/ffx_denoiser_shadows_filter.h, to WGSL, with upstream's
// names and order (src/LICENSE-amd-fidelityfx-denoiser.txt):
/**********************************************************************
Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
********************************************************************/
// Changed: translated to WGSL, out parameters as returned structs, and
// float16_t values as f32, which pack2x16float and unpack2x16float pack in
// the group's memory as upstream's PackFloat16 and UnpackFloat16 do. The
// input arrives packed as the caller keeps it and stays so in the group's
// memory, where upstream packs it there; the caller's
// FFX_DNSR_Shadows_UnpackInput unpacks it. The tile's metadata reaches
// every thread of the group through workgroupUniformLoad, which WGSL needs
// before the branch whose barrier follows; the caller's
// FFX_DNSR_Shadows_ReadTileMetaData takes the thread, so that one thread
// of the group reads it for all. The centre's depth, and by it whether the
// centre receives shadows, come from the group's memory once its threads
// have filled it, where upstream reads both again from the caller (225
// and 229), two of a thread's fourteen loads (D-118). The caller reads linear depth,
// so the depth is not linearised through the inverse projection, and a
// sky neighbour, and the centre, are skipped, where upstream weighs them
// by zero; a neighbour is the sky where the caller says so of its depth
// (FFX_DNSR_Shadows_IsShadowReciever), where upstream tests its projected
// depth against 0 and 1, which a linear depth's sign does not say: behind
// an orthographic camera's plane a receiver's is negative (D-134). Whether
// a pass writes a cleared tile is the caller's (FilterSoftShadowsPass's
// `write_cleared`), where upstream's second pass of three skips it, so
// that a chain of other lengths ends in a pass that writes it. The loops'
// literal bounds are named (AR-12).
// The caller's lanes (traced_denoise_lanes_*.wgsl: the FfxDnsr* types) are
// the slots filtered together, a lane each, where upstream filters one
// light a dispatch: the input, the shadow similarity, the sums and the
// results are per lane, and the depth, normals and their weights, which
// upstream loads and computes again for every light, once; a lane whose
// tile is cleared is computed with the rest and takes the cleared tile's
// values, and the group skips only when every lane's tile is cleared.
// With one lane this is upstream's filter of one light. The caller
// supplies the FFX_DNSR_Shadows_* callbacks upstream's host shader does,
// and FFX_DNSR_Shadows_UnpackInput.

var<workgroup> g_FFX_DNSR_Shadows_shared_input:array<array<FfxDnsrUint,16>,16>;
var<workgroup> g_FFX_DNSR_Shadows_shared_depth:array<array<f32,16>,16>;
var<workgroup> g_FFX_DNSR_Shadows_shared_normals_xy:array<array<u32,16>,16>;
var<workgroup> g_FFX_DNSR_Shadows_shared_normals_zw:array<array<u32,16>,16>;

fn FFX_DNSR_Shadows_PackFloat16(v:vec2<f32>)->u32 {
 return pack2x16float(v);
}

fn FFX_DNSR_Shadows_UnpackFloat16(a:u32)->vec2<f32> {
 return unpack2x16float(a);
}

// The lanes' filter inputs: mean and variance.
struct FFX_DNSR_Shadows_Input {
 mean:FfxDnsrFloat,
 variance:FfxDnsrFloat,
}

const FFX_DNSR_SHADOWS_LOG2_E:f32=1.4426950408889634;
// Generic fallback loop bound (AR-12) for any non-standard step size.
const FFX_DNSR_SHADOWS_MAX_TILE_LOADS:u32=4u;

fn FFX_DNSR_Shadows_LoadInputFromGroupSharedMemory(idx:vec2<i32>)->FFX_DNSR_Shadows_Input {
 return FFX_DNSR_Shadows_UnpackInput(g_FFX_DNSR_Shadows_shared_input[idx.y][idx.x]);
}

fn FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(idx:vec2<i32>)->FfxDnsrFloat {
 return FFX_DNSR_Shadows_UnpackVariance(g_FFX_DNSR_Shadows_shared_input[idx.y][idx.x]);
}

fn FFX_DNSR_Shadows_LoadDepthFromGroupSharedMemory(idx:vec2<i32>)->f32 {
 return g_FFX_DNSR_Shadows_shared_depth[idx.y][idx.x];
}

fn FFX_DNSR_Shadows_LoadNormalsFromGroupSharedMemory(idx:vec2<i32>)->vec3<f32> {
 var normals:vec3<f32>;
 let xy=FFX_DNSR_Shadows_UnpackFloat16(g_FFX_DNSR_Shadows_shared_normals_xy[idx.y][idx.x]);
 normals.x=xy.x;
 normals.y=xy.y;
 normals.z=FFX_DNSR_Shadows_UnpackFloat16(g_FFX_DNSR_Shadows_shared_normals_zw[idx.y][idx.x]).x;
 return normals;
}

fn FFX_DNSR_Shadows_StoreInGroupSharedMemory(idx:vec2<i32>,normals:vec3<f32>,input:FfxDnsrUint,depth:f32) {
 g_FFX_DNSR_Shadows_shared_input[idx.y][idx.x]=input;
 g_FFX_DNSR_Shadows_shared_depth[idx.y][idx.x]=depth;
 g_FFX_DNSR_Shadows_shared_normals_xy[idx.y][idx.x]=FFX_DNSR_Shadows_PackFloat16(normals.xy);
 g_FFX_DNSR_Shadows_shared_normals_zw[idx.y][idx.x]=FFX_DNSR_Shadows_PackFloat16(vec2(normals.z,0.));
}

struct FFX_DNSR_Shadows_Loaded {
 normals:vec3<f32>,
 input:FfxDnsrUint,
 depth:f32,
}

fn FFX_DNSR_Shadows_LoadTexel(p_raw:vec2<i32>,dims_max:vec2<i32>)->FFX_DNSR_Shadows_Loaded {
 let p=clamp(p_raw,vec2(0),dims_max);
 return FFX_DNSR_Shadows_Loaded(
  FFX_DNSR_Shadows_ReadNormals(p),
  FFX_DNSR_Shadows_ReadInput(p),
  FFX_DNSR_Shadows_ReadDepth(p),
 );
}

fn FFX_DNSR_Shadows_InitializeGroupSharedMemory(gid:vec2<u32>,gtid_in:vec2<u32>,stepsize:u32) {
 let dims_max=vec2<i32>(FFX_DNSR_Shadows_GetBufferDimensions())-1;
 let lane=gtid_in.y*8u+gtid_in.x;
 if stepsize==1u {
  // 10×10 = 100 texels: all 64 threads load the 2D-coalesced 8×8 center
  // [1..8]×[1..8]; threads 0..35 load the 1-texel halo in parallel.
  let origin=vec2<i32>(gid*8u)-vec2(1);
  let l0=vec2<i32>(gtid_in)+vec2(1);
  let loaded0=FFX_DNSR_Shadows_LoadTexel(origin+l0,dims_max);
  let has1=lane<36u;
  var l1=vec2(0);
  var loaded1=loaded0;
  if has1 {
   if lane<10u {
    l1=vec2<i32>(i32(lane),0);
   } else if lane<20u {
    l1=vec2<i32>(i32(lane-10u),9);
   } else if lane<28u {
    l1=vec2<i32>(0,i32(lane-19u));
   } else {
    l1=vec2<i32>(9,i32(lane-27u));
   }
   loaded1=FFX_DNSR_Shadows_LoadTexel(origin+l1,dims_max);
  }
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(l0,loaded0.normals,loaded0.input,loaded0.depth);
  if has1 {
   FFX_DNSR_Shadows_StoreInGroupSharedMemory(l1,loaded1.normals,loaded1.input,loaded1.depth);
  }
 } else if stepsize==2u {
  // 12×12 = 144 texels: all 64 threads load the 2D-coalesced 8×8 center
  // [2..9]×[2..9], plus top/bottom 12×2 strips and left 2×8 strip (64
  // threads), and threads 0..15 load the right 2×8 strip.
  let origin=vec2<i32>(gid*8u)-vec2(2);
  let l0=vec2<i32>(gtid_in)+vec2(2);
  var l1:vec2<i32>;
  if lane<12u {
   l1=vec2<i32>(i32(lane),0);
  } else if lane<24u {
   l1=vec2<i32>(i32(lane-12u),1);
  } else if lane<36u {
   l1=vec2<i32>(i32(lane-24u),10);
  } else if lane<48u {
   l1=vec2<i32>(i32(lane-36u),11);
  } else {
   let t=lane-48u;
   l1=vec2<i32>(i32(t&1u),i32((t>>1u)+2u));
  }
  let loaded0=FFX_DNSR_Shadows_LoadTexel(origin+l0,dims_max);
  let loaded1=FFX_DNSR_Shadows_LoadTexel(origin+l1,dims_max);
  let has2=lane<16u;
  var l2=vec2(0);
  var loaded2=loaded0;
  if has2 {
   l2=vec2<i32>(i32((lane&1u)+10u),i32((lane>>1u)+2u));
   loaded2=FFX_DNSR_Shadows_LoadTexel(origin+l2,dims_max);
  }
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(l0,loaded0.normals,loaded0.input,loaded0.depth);
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(l1,loaded1.normals,loaded1.input,loaded1.depth);
  if has2 {
   FFX_DNSR_Shadows_StoreInGroupSharedMemory(l2,loaded2.normals,loaded2.input,loaded2.depth);
  }
 } else if stepsize==4u {
  // 16×16 = 256 texels: issue all 4 coalesced 8×8 quadrant loads in parallel.
  let did=vec2<i32>(gid*8u+gtid_in)-4;
  let gtid=vec2<i32>(gtid_in);
  let loaded0=FFX_DNSR_Shadows_LoadTexel(did,dims_max);
  let loaded1=FFX_DNSR_Shadows_LoadTexel(did+vec2(8,0),dims_max);
  let loaded2=FFX_DNSR_Shadows_LoadTexel(did+vec2(0,8),dims_max);
  let loaded3=FFX_DNSR_Shadows_LoadTexel(did+vec2(8,8),dims_max);
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(gtid,loaded0.normals,loaded0.input,loaded0.depth);
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(gtid+vec2(8,0),loaded1.normals,loaded1.input,loaded1.depth);
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(gtid+vec2(0,8),loaded2.normals,loaded2.input,loaded2.depth);
  FFX_DNSR_Shadows_StoreInGroupSharedMemory(gtid+vec2(8,8),loaded3.normals,loaded3.input,loaded3.depth);
 } else {
  let halo=i32(stepsize);
  let origin=vec2<i32>(gid*8u)-vec2(halo);
  let tile_dim=8u+2u*stepsize;
  let tile_texels=tile_dim*tile_dim;
  for (var i=0u;i<FFX_DNSR_SHADOWS_MAX_TILE_LOADS;i++) {
   let idx=lane+i*64u;
   if idx>=tile_texels {
    break;
   }
   let local=vec2<i32>(i32(idx%tile_dim),i32(idx/tile_dim));
   let loaded=FFX_DNSR_Shadows_LoadTexel(origin+local,dims_max);
   FFX_DNSR_Shadows_StoreInGroupSharedMemory(local,loaded.normals,loaded.input,loaded.depth);
  }
 }
}

fn FFX_DNSR_Shadows_GetNormalSimilarity(x1:vec3<f32>,x2:vec3<f32>)->f32 {
 let d=saturate(dot(x1,x2));
 let d2=d*d;
 let d4=d2*d2;
 let d8=d4*d4;
 let d16=d8*d8;
 return d16*d16;
}

// The caller's depth is linear already (see the header), where upstream
// linearises a projected depth through the inverse projection.
fn FFX_DNSR_Shadows_GetLinearDepth(did:vec2<u32>,depth:f32)->f32 {
 return depth;
}

// The filters' radius in steps, upstream's literal k (AR-12).
const FFX_DNSR_SHADOWS_FILTER_RADIUS:i32=1;

fn FFX_DNSR_Shadows_FetchFilteredVarianceFromGroupSharedMemory(pos:vec2<i32>)->FfxDnsrFloat {
 let v_center=FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos);
 let v_card=FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(-1,0))
  +FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(1,0))
  +FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(0,-1))
  +FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(0,1));
 let v_diag=FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(-1,-1))
  +FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(1,-1))
  +FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(-1,1))
  +FFX_DNSR_Shadows_LoadVarianceFromGroupSharedMemory(pos+vec2(1,1));
 return v_center*.25+v_card*.125+v_diag*.0625;
}

struct FFX_DNSR_Shadows_Sums {
 weight_sum:FfxDnsrFloat,
 mean_sum:FfxDnsrFloat,
 variance_sum:FfxDnsrFloat,
}

fn FFX_DNSR_Shadows_DenoiseFromGroupSharedMemory(did:vec2<u32>,gtid:vec2<u32>,depth:f32,stepsize:u32)->FFX_DNSR_Shadows_Sums {
 // Load our center sample
 let shadow_center=FFX_DNSR_Shadows_LoadInputFromGroupSharedMemory(vec2<i32>(gtid));
 let normal_center=FFX_DNSR_Shadows_LoadNormalsFromGroupSharedMemory(vec2<i32>(gtid));

 var weight_sum=FfxDnsrFloat(1.);
 var mean_sum=shadow_center.mean;
 var variance_sum=shadow_center.variance;

 let variance=FFX_DNSR_Shadows_FetchFilteredVarianceFromGroupSharedMemory(vec2<i32>(gtid));
 let inv_depth_sigma=-FFX_DNSR_SHADOWS_LOG2_E/FFX_DNSR_Shadows_GetDepthSimilaritySigma();
 let inv_shadow_sigma=FfxDnsrFloat(-FFX_DNSR_SHADOWS_LOG2_E)*inverseSqrt(max(variance+1e-9,FfxDnsrFloat(0.)));
 let depth_center=FFX_DNSR_Shadows_GetLinearDepth(did,depth); // linearize the depth value

 // Iterate filter kernel (radius 1: |x|, |y| in {0, 1}, weights 1 and 2/3)
 let k=FFX_DNSR_SHADOWS_FILTER_RADIUS;

 for (var y=-k;y<=k;y++) {
  let ky=select(1.,2./3.,y!=0);
  for (var x=-k;x<=k;x++) {
   // Should we process this sample?
   let step=vec2(x,y)*i32(stepsize);
   let gtid_idx=vec2<i32>(gtid)+step;
   let did_idx=vec2<i32>(did)+step;

   var depth_neigh=FFX_DNSR_Shadows_LoadDepthFromGroupSharedMemory(gtid_idx);

   // Zero weight for sky pixels, by the caller's reading of the depth it
   // gives them, and the centre, already summed.
   if (x==0 && y==0) || !FFX_DNSR_Shadows_IsShadowReciever(depth_neigh) {
    continue;
   }

   let normal_neigh=FFX_DNSR_Shadows_LoadNormalsFromGroupSharedMemory(gtid_idx);
   let shadow_neigh=FFX_DNSR_Shadows_LoadInputFromGroupSharedMemory(gtid_idx);

   // Fetch our filtering values
   depth_neigh=FFX_DNSR_Shadows_GetLinearDepth(vec2<u32>(max(did_idx,vec2(0))),depth_neigh);

   // Evaluate the edge-stopping function: combine the depth and shadow
   // exponentials into a single exp2 call per neighbor.
   let kw=select(1.,2./3.,x!=0)*ky;
   let w_geom=kw*FFX_DNSR_Shadows_GetNormalSimilarity(normal_center,normal_neigh);
   let w=w_geom*exp2(abs(depth_center-depth_neigh)*inv_depth_sigma+abs(shadow_center.mean-shadow_neigh.mean)*inv_shadow_sigma);

   // Accumulate the filtered sample
   mean_sum+=w*shadow_neigh.mean;
   variance_sum+=w*w*shadow_neigh.variance;
   weight_sum+=w;
  }
 }
 return FFX_DNSR_Shadows_Sums(weight_sum,mean_sum,variance_sum);
}

fn FFX_DNSR_Shadows_ApplyFilterWithPrecache(gid:vec2<u32>,did:vec2<u32>,gtid_in:vec2<u32>,stepsize:u32)->FFX_DNSR_Shadows_Input {
 var weight_sum=FfxDnsrFloat(1.);
 var mean_sum=FfxDnsrFloat(0.);
 var variance_sum=FfxDnsrFloat(0.);

 FFX_DNSR_Shadows_InitializeGroupSharedMemory(gid,gtid_in,stepsize);
 workgroupBarrier();
 // The centre's depth, which says whether it receives shadows, from the
 // group's memory, where the thread that loaded it put it.
 let gtid=gtid_in+vec2(stepsize); // Center threads in groupshared memory
 let depth=FFX_DNSR_Shadows_LoadDepthFromGroupSharedMemory(vec2<i32>(gtid));
 let needs_denoiser=FFX_DNSR_Shadows_IsShadowReciever(depth);
 if needs_denoiser {
  let sums=FFX_DNSR_Shadows_DenoiseFromGroupSharedMemory(did,gtid,depth,stepsize);
  weight_sum=sums.weight_sum;
  mean_sum=sums.mean_sum;
  variance_sum=sums.variance_sum;
 }

 let mean=mean_sum/weight_sum;
 let variance=variance_sum/(weight_sum*weight_sum);
 return FFX_DNSR_Shadows_Input(mean,variance);
}

struct FFX_DNSR_Shadows_TileMetaData {
 is_cleared:FfxDnsrBool,
 all_in_light:FfxDnsrBool,
}

fn FFX_DNSR_Shadows_ReadTileMetaDataOf(gid:vec2<u32>,gtid:vec2<u32>)->FFX_DNSR_Shadows_TileMetaData {
 let meta_data=FFX_DNSR_Shadows_ReadTileMetaData(gid,gtid);
 return FFX_DNSR_Shadows_TileMetaData((meta_data&FfxDnsrUint(TILE_META_DATA_CLEAR_MASK))!=FfxDnsrUint(0u),(meta_data&FfxDnsrUint(TILE_META_DATA_LIGHT_MASK))!=FfxDnsrUint(0u));
}

struct FFX_DNSR_Shadows_FilterResult {
 results:FFX_DNSR_Shadows_Input,
 write_results:bool,
}

// `write_cleared`: whether the pass writes a cleared tile, its value, as
// upstream's every pass but its second of three does; that pass's target
// holds the value already, as the tile classification wrote it.
fn FFX_DNSR_Shadows_FilterSoftShadowsPass(gid:vec2<u32>,gtid:vec2<u32>,did:vec2<u32>,write_cleared:bool,stepsize:u32)->FFX_DNSR_Shadows_FilterResult {
 let meta_data=FFX_DNSR_Shadows_ReadTileMetaDataOf(gid,gtid);

 let cleared=FFX_DNSR_Shadows_Input(select(FfxDnsrFloat(0.),FfxDnsrFloat(1.),meta_data.all_in_light),FfxDnsrFloat(0.));
 if ffx_dnsr_all(meta_data.is_cleared) {
  return FFX_DNSR_Shadows_FilterResult(cleared,write_cleared);
 }
 let filtered=FFX_DNSR_Shadows_ApplyFilterWithPrecache(gid,did,gtid,stepsize);
 let results=FFX_DNSR_Shadows_Input(
  select(filtered.mean,cleared.mean,meta_data.is_cleared),
  select(filtered.variance,cleared.variance,meta_data.is_cleared),
 );
 return FFX_DNSR_Shadows_FilterResult(results,true);
}
