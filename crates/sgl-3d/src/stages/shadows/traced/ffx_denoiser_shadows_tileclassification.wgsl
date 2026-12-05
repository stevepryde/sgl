// Ports AMD FidelityFX Denoiser d7dfecbabe7b9523b14e7b067216e06b86e8d189,
// ffx-shadows-dnsr/ffx_denoiser_shadows_tileclassification.h, to WGSL,
// with upstream's names and order (src/LICENSE-amd-fidelityfx-denoiser.txt):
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
// Changed: translated to WGSL, out parameters as returned structs. The
// thread group's all-true takes the workgroup fallback alone (28–45), its
// count an atomic that the threads voting false set by atomicOr, where
// upstream's each store 1 to a plain integer at once, which WGSL holds a
// data race, and read through workgroupUniformLoad, which WGSL needs before
// the branches whose barriers follow and which synchronises the group
// itself, so upstream's barrier before the read is not kept; subgroups are
// a measured specialisation later. QuadReadAcrossX and QuadReadAcrossY read the 2×2 quad's
// neighbours through workgroup memory, WGSL having no quad operations
// without subgroups, so GetClosestVelocity takes the thread's place in the
// group. The velocity is the surface's motion in UV already, the current
// position less the previous, so GetClosestVelocity returns it unscaled
// where upstream converts from NDC. IsDisoccluded compares linear depths in
// the previous view directly, as the stage keeps its previous depth linear
// (FFX_DNSR_Shadows_GetPreviousLinearDepth and
// FFX_DNSR_Shadows_ReadPreviousLinearDepth stand in for the reprojection
// matrix and the previous depth buffer), so FFX_DNSR_Shadows_GetLinearDepth,
// which only IsDisoccluded calls, is dropped with the inverse projection it
// reads (FFX_DNSR_Shadows_GetProjectionInverse). The depth the pixel's
// surface is expected to have had is the caller's, given the surface, where
// upstream reprojects its current point through the camera
// (ReprojectionMatrix), which holds for a still surface alone and rejects
// the moments of one the camera follows; a surface without one (on or
// behind the previous camera), which the caller says beside the depth
// (FFX_DNSR_Shadows_PreviousLinearDepth), is disoccluded, where a depth of
// 0 or less stood for none: an orthographic camera's near plane may lie
// behind it, and the receivers between the two hold negative depths, which
// then never kept their moments. The tolerance is a share of a length the
// caller gives for the depth (FFX_DNSR_Shadows_GetDepthToleranceScale),
// where upstream divides the difference by the depth: the depth's
// magnitude where upstream's assumption holds, a perspective projection,
// whose pixels span a length that grows with it, and the view's extent
// under an orthographic one, whose depth is the distance from the camera's
// plane, which its picture does not depend on (D-136). The two depths are
// still compared as they are, so a surface behind the camera's plane is
// not one as far in front of it. The view vector the tolerance widens by
// is the caller's too (FFX_DNSR_Shadows_GetViewDirection), where upstream
// takes it toward the eye (FFX_DNSR_Shadows_GetEye), which an orthographic
// camera's rays do not meet at (D-134).
// The previous moments are read where the history is, at history_uv
// (FFX_DNSR_Shadows_ReadPreviousMomentsBuffer), where upstream loads them
// at the texel it falls in (history_pos, dropped), which holds them still
// under a motion of less than half a texel a frame (D-147).
// IsDisoccluded's z_alignment is kept within [0, 1] (D-118), which
// upstream leaves open (116–117): a shading normal facing away from the
// view takes 1 - dot(view, N) to 2 and its eighth power to 256, so the
// depth tolerance, meant to end at 10% of the depth edge on, reached 231%
// at a dot of -0.5 and 23 times the depth at -1, under which no surface
// revealed behind another is disoccluded; and a normal a rounding longer
// than 1 that faces the view takes it below 0, where WGSL leaves pow
// undefined. A pixel's surface reaches the callbacks that read its depth,
// velocity, normals and expected depth as one value the caller reads once
// (FFX_DNSR_Shadows_ReadSurface, from the depth
// FFX_DNSR_Shadows_ReadReceiverDepth reads before the group's skips, which
// IsShadowReciever takes), where upstream hands each callback the pixel
// and each reads the caller's textures again (D-118). The loops' literal bounds
// are named (AR-12). The caller's lanes (traced_denoise_lanes_*.wgsl: the
// FfxDnsr* types) are the slots classified together, a lane each, where
// upstream classifies one light a dispatch: the tile masks, the region's
// search, the local neighbourhood, the moments and the history are per
// lane, and the depth, velocity, normals and disocclusion, which upstream
// computes again for every light, once; a lane whose tile upstream would
// skip is computed with the rest and takes the values upstream's skip
// writes, and the group skips only when every lane would, the lanes'
// all-true votes being bits of one atomic word, so that no lane's vote
// overwrites another's. With one lane this is upstream's classification of
// one light. The caller supplies the FFX_DNSR_Shadows_* callbacks
// upstream's host shader does.

var<workgroup> g_FFX_DNSR_Shadows_false_count:atomic<u32>;
fn FFX_DNSR_Shadows_ThreadGroupAllTrue(val:bool)->bool {
 workgroupBarrier();
 atomicStore(&g_FFX_DNSR_Shadows_false_count,0u);
 workgroupBarrier();
 if !val {
  atomicOr(&g_FFX_DNSR_Shadows_false_count,1u);
 }
 return workgroupUniformLoad(&g_FFX_DNSR_Shadows_false_count)==0u;
}
// ThreadGroupAllTrue for each lane: lane i's false vote is bit i of one
// word (FFX_DNSR_LANE_BITS), which the group's invocations set by
// atomicOr.
var<workgroup> g_FFX_DNSR_Shadows_false_lanes:atomic<u32>;
fn FFX_DNSR_Shadows_ThreadGroupAllTrueLanes(val:FfxDnsrBool)->FfxDnsrBool {
 workgroupBarrier();
 atomicStore(&g_FFX_DNSR_Shadows_false_lanes,0u);
 workgroupBarrier();
 let votes=select(FFX_DNSR_LANE_BITS,FfxDnsrUint(0u),val);
 let false_lanes=ffx_dnsr_or(votes);
 if false_lanes!=0u {
  atomicOr(&g_FFX_DNSR_Shadows_false_lanes,false_lanes);
 }
 return (FfxDnsrUint(workgroupUniformLoad(&g_FFX_DNSR_Shadows_false_lanes))&FFX_DNSR_LANE_BITS)==FfxDnsrUint(0u);
}

// The lanes' moments: mean, variance and temporal sample count.
struct FFX_DNSR_Shadows_Moments {
 m:FfxDnsrFloat,
 s:FfxDnsrFloat,
 count:FfxDnsrFloat,
}

struct FFX_DNSR_Shadows_SpatialRegion {
 all_in_light:FfxDnsrBool,
 all_in_shadow:FfxDnsrBool,
}

fn FFX_DNSR_Shadows_SearchSpatialRegion(gid:vec2<u32>)->FFX_DNSR_Shadows_SpatialRegion {
 // The spatial passes can reach a total region of 1+2+4 = 7x7 around each block.
 // The masks are 8x4, so we need a larger vertical stride

 // Visualization - each x represents a 4x4 block, xx is one entire 8x4 mask as read from the raytracer result
 // Same for yy, these are the ones we are working on right now

 // xx xx xx
 // xx xx xx
 // xx yy xx <-- yy here is the base_tile below
 // xx yy xx
 // xx xx xx
 // xx xx xx

 // All of this should result in scalar ops
 let base_tile=vec2<i32>(FFX_DNSR_Shadows_GetTileIndexFromPixelPosition(gid*vec2(8u,8u)));

 // Load the entire region of masks in a scalar fashion
 var combined_or_mask=FfxDnsrUint(0u);
 var combined_and_mask=FfxDnsrUint(0xFFFFFFFFu);
 let dimensions=FFX_DNSR_Shadows_GetBufferDimensions();
 let tiles=vec2<i32>(vec2(FFX_DNSR_Shadows_RoundedDivide(dimensions.x,8u),FFX_DNSR_Shadows_RoundedDivide(dimensions.y,4u)));
 for (var j=-FFX_DNSR_SHADOWS_REGION_ROWS_ABOVE;j<=FFX_DNSR_SHADOWS_REGION_ROWS_BELOW;j++) {
  for (var i=-FFX_DNSR_SHADOWS_REGION_COLUMNS;i<=FFX_DNSR_SHADOWS_REGION_COLUMNS;i++) {
   let tile_index=clamp(base_tile+vec2(i,j),vec2(0),tiles-1);
   let linear_tile_index=FFX_DNSR_Shadows_LinearTileIndex(vec2<u32>(tile_index),dimensions.x);
   let shadow_mask=FFX_DNSR_Shadows_ReadRaytracedShadowMask(linear_tile_index);

   combined_or_mask=combined_or_mask|shadow_mask;
   combined_and_mask=combined_and_mask&shadow_mask;
  }
 }

 return FFX_DNSR_Shadows_SpatialRegion(combined_and_mask==FfxDnsrUint(0xFFFFFFFFu),combined_or_mask==FfxDnsrUint(0u));
}

fn FFX_DNSR_Shadows_IsDisoccluded(did:vec2<u32>,surface:FFX_DNSR_Shadows_Surface,depth:f32,velocity:vec2<f32>)->bool {
 let texel_size=FFX_DNSR_Shadows_GetInvBufferDimensions();
 let uv=(vec2<f32>(did)+.5)*texel_size;
 let ndc=(2.*uv-1.)*vec2(1.,-1.);
 let previous_uv=uv-velocity;

 var is_disoccluded=true;
 if all(previous_uv>vec2(0.)) && all(previous_uv<vec2(1.)) {
  // Read the center values
  let normal=FFX_DNSR_Shadows_ReadNormals(surface);

  // How aligned with the view vector? (the more Z aligned, the higher the depth errors)
  let homogeneous=FFX_DNSR_Shadows_GetViewProjectionInverse()*vec4(ndc,depth,1.);
  let world_position=homogeneous.xyz/homogeneous.w; // perspective divide
  let view_direction=FFX_DNSR_Shadows_GetViewDirection(world_position);
  // Kept within [0, 1], which upstream leaves open (the header, D-118).
  var z_alignment=saturate(1.-dot(view_direction,normal));
  z_alignment=pow(z_alignment,8.);

  // Calculate the depth difference on the previous frame's jittered depth grid
  // while keeping history_uv on the stable unjittered grid.
  let linear_depth=FFX_DNSR_Shadows_GetPreviousLinearDepth(surface,world_position); // get linear depth
  let previous_depth_uv=previous_uv+FFX_DNSR_Shadows_GetJitterDelta();
  let depth_difference=FFX_DNSR_Shadows_PreviousDepthDifference(previous_depth_uv,linear_depth.depth);

  // Resolve into the disocclusion mask, the tolerance a share of the
  // caller's length for the depth (the header).
  let depth_tolerance=mix(1e-2,1e-1,z_alignment)*FFX_DNSR_Shadows_GetDepthToleranceScale(linear_depth.depth);
  is_disoccluded=!linear_depth.known || depth_difference>=depth_tolerance;
 }

 return is_disoccluded;
}

// The 2×2 quads' depths and velocities, exchanged across x and then y, as
// QuadReadAcrossX and QuadReadAcrossY read them.
var<workgroup> g_FFX_DNSR_Shadows_quad_depth:array<f32,64>;
var<workgroup> g_FFX_DNSR_Shadows_quad_velocity:array<vec2<f32>,64>;

fn FFX_DNSR_Shadows_GetClosestVelocity(surface:FFX_DNSR_Shadows_Surface,gtid:vec2<u32>,depth:f32)->vec2<f32> {
 var closest_velocity=FFX_DNSR_Shadows_ReadVelocity(surface);
 var closest_depth=depth;

 let lane=gtid.y*8u+gtid.x;
 g_FFX_DNSR_Shadows_quad_depth[lane]=closest_depth;
 g_FFX_DNSR_Shadows_quad_velocity[lane]=closest_velocity;
 workgroupBarrier();
 var new_depth=g_FFX_DNSR_Shadows_quad_depth[lane^1u];
 var new_velocity=g_FFX_DNSR_Shadows_quad_velocity[lane^1u];
 // INVERTED_DEPTH_RANGE
 if new_depth>closest_depth {
  closest_depth=new_depth;
  closest_velocity=new_velocity;
 }

 workgroupBarrier();
 g_FFX_DNSR_Shadows_quad_depth[lane]=closest_depth;
 g_FFX_DNSR_Shadows_quad_velocity[lane]=closest_velocity;
 workgroupBarrier();
 new_depth=g_FFX_DNSR_Shadows_quad_depth[lane^8u];
 new_velocity=g_FFX_DNSR_Shadows_quad_velocity[lane^8u];
 // INVERTED_DEPTH_RANGE
 if new_depth>closest_depth {
  closest_depth=new_depth;
  closest_velocity=new_velocity;
 }

 return closest_velocity;
}

const KERNEL_RADIUS:i32=8;
// The loops' bounds upstream writes as literals (AR-12): the tiles about a
// group's that SearchSpatialRegion reads, from two rows above to three
// below and a column each side; and the pixels of a tile's row, whose
// bits HorizontalNeighborhood weighs either side of the centre.
const FFX_DNSR_SHADOWS_REGION_ROWS_ABOVE:i32=2;
const FFX_DNSR_SHADOWS_REGION_ROWS_BELOW:i32=3;
const FFX_DNSR_SHADOWS_REGION_COLUMNS:i32=1;
const FFX_DNSR_SHADOWS_TILE_ROW:i32=8;
// Upstream's kernel weight exp(-3 i² / (KERNEL_RADIUS + 1)²), normalised
// by the sum over the kernel, which upstream's compiler folds once
// ("Statically initialize kernel_weights_sum"): constants here, which
// WGSL evaluates, where a loop in the function would run on every call.
const FFX_DNSR_SHADOWS_KERNEL_EXPONENT:f32=-3./f32((KERNEL_RADIUS+1)*(KERNEL_RADIUS+1));
const FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM:f32=1.+2.*(
 exp(1.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(4.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(9.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(16.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(25.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(36.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(49.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)+
 exp(64.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)
);
const FFX_DNSR_SHADOWS_KERNEL_WEIGHTS=array<f32,KERNEL_RADIUS+1>(
 1./FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(1.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(4.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(9.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(16.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(25.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(36.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(49.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
 exp(64.*FFX_DNSR_SHADOWS_KERNEL_EXPONENT)/FFX_DNSR_SHADOWS_KERNEL_WEIGHTS_SUM,
);
fn FFX_DNSR_Shadows_KernelWeight(i:f32)->f32 {
 return FFX_DNSR_SHADOWS_KERNEL_WEIGHTS[u32(i)];
}

fn FFX_DNSR_Shadows_AccumulateMoments(value:FfxDnsrFloat,weight:f32,moments:ptr<function,FfxDnsrFloat>) {
 // We get value from the horizontal neighborhood calculations. Thus, it's both mean and variance due to using one sample per pixel
 *moments+=value*weight;
}

// The horizontal part of a 17x17 local neighborhood kernel
fn FFX_DNSR_Shadows_HorizontalNeighborhood(did:vec2<i32>)->FfxDnsrFloat {
 let base_did=did;

 // Prevent vertical out of bounds access
 if (base_did.y<0) || (base_did.y>=i32(FFX_DNSR_Shadows_GetBufferDimensions().y)) {
  return FfxDnsrFloat(0.);
 }

 let tile_index=FFX_DNSR_Shadows_GetTileIndexFromPixelPosition(vec2<u32>(base_did));
 let linear_tile_index=FFX_DNSR_Shadows_LinearTileIndex(tile_index,FFX_DNSR_Shadows_GetBufferDimensions().x);

 let left_tile_index=i32(linear_tile_index)-1;
 let center_tile_index=i32(linear_tile_index);
 let right_tile_index=i32(linear_tile_index)+1;

 let is_first_tile_in_row=tile_index.x==0u;
 let is_last_tile_in_row=tile_index.x==(FFX_DNSR_Shadows_RoundedDivide(FFX_DNSR_Shadows_GetBufferDimensions().x,8u)-1u);

 var left_tile=FfxDnsrUint(0u);
 if !is_first_tile_in_row {
  left_tile=FFX_DNSR_Shadows_ReadRaytracedShadowMask(u32(left_tile_index));
 }
 let center_tile=FFX_DNSR_Shadows_ReadRaytracedShadowMask(u32(center_tile_index));
 var right_tile=FfxDnsrUint(0u);
 if !is_last_tile_in_row {
  right_tile=FFX_DNSR_Shadows_ReadRaytracedShadowMask(u32(right_tile_index));
 }

 // Construct a single uint with the lowest 17bits containing the horizontal part of the local neighborhood.

 // First extract the 8 bits of our row in each of the neighboring tiles
 let row_base_index=(u32(did.y)%4u)*8u;
 let left=(left_tile>>FfxDnsrUint(row_base_index))&FfxDnsrUint(0xFFu);
 let center=(center_tile>>FfxDnsrUint(row_base_index))&FfxDnsrUint(0xFFu);
 let right=(right_tile>>FfxDnsrUint(row_base_index))&FfxDnsrUint(0xFFu);

 // Combine them into a single mask containting [left, center, right] from least significant to most significant bit
 var neighborhood=left|(center<<FfxDnsrUint(8u))|(right<<FfxDnsrUint(16u));

 // Make sure our pixel is at bit position 9 to get the highest contribution from the filter kernel
 let bit_index_in_row=u32(did.x)%8u;
 neighborhood=neighborhood>>FfxDnsrUint(bit_index_in_row); // Shift out bits to the right, so the center bit ends up at bit 9.

 var moment=FfxDnsrFloat(0.); // For one sample per pixel this is both, mean and variance

 // First 8 bits up to the center pixel
 var mask:u32;
 for (var i=0;i<FFX_DNSR_SHADOWS_TILE_ROW;i++) {
  mask=1u<<u32(i);
  moment+=select(FfxDnsrFloat(0.),FfxDnsrFloat(FFX_DNSR_Shadows_KernelWeight(f32(FFX_DNSR_SHADOWS_TILE_ROW-i))),(FfxDnsrUint(mask)&neighborhood)!=FfxDnsrUint(0u));
 }

 // Center pixel
 mask=1u<<u32(FFX_DNSR_SHADOWS_TILE_ROW);
 moment+=select(FfxDnsrFloat(0.),FfxDnsrFloat(FFX_DNSR_Shadows_KernelWeight(0.)),(FfxDnsrUint(mask)&neighborhood)!=FfxDnsrUint(0u));

 // Last 8 bits
 for (var i=1;i<=FFX_DNSR_SHADOWS_TILE_ROW;i++) {
  mask=1u<<u32(FFX_DNSR_SHADOWS_TILE_ROW+i);
  moment+=select(FfxDnsrFloat(0.),FfxDnsrFloat(FFX_DNSR_Shadows_KernelWeight(f32(i))),(FfxDnsrUint(mask)&neighborhood)!=FfxDnsrUint(0u));
 }

 return moment;
}

var<workgroup> g_FFX_DNSR_Shadows_neighborhood:array<array<FfxDnsrFloat,24>,8>;

fn FFX_DNSR_Shadows_ComputeLocalNeighborhood(did:vec2<i32>,gtid:vec2<i32>)->FfxDnsrFloat {
 var local_neighborhood=FfxDnsrFloat(0.);

 let upper=FFX_DNSR_Shadows_HorizontalNeighborhood(vec2(did.x,did.y-8));
 let center=FFX_DNSR_Shadows_HorizontalNeighborhood(vec2(did.x,did.y));
 let lower=FFX_DNSR_Shadows_HorizontalNeighborhood(vec2(did.x,did.y+8));

 g_FFX_DNSR_Shadows_neighborhood[gtid.x][gtid.y]=upper;
 g_FFX_DNSR_Shadows_neighborhood[gtid.x][gtid.y+8]=center;
 g_FFX_DNSR_Shadows_neighborhood[gtid.x][gtid.y+16]=lower;

 workgroupBarrier();

 // First combine the own values.
 // KERNEL_RADIUS pixels up is own upper and KERNEL_RADIUS pixels down is own lower value
 FFX_DNSR_Shadows_AccumulateMoments(center,FFX_DNSR_Shadows_KernelWeight(0.),&local_neighborhood);
 FFX_DNSR_Shadows_AccumulateMoments(upper,FFX_DNSR_Shadows_KernelWeight(f32(KERNEL_RADIUS)),&local_neighborhood);
 FFX_DNSR_Shadows_AccumulateMoments(lower,FFX_DNSR_Shadows_KernelWeight(f32(KERNEL_RADIUS)),&local_neighborhood);

 // Then read the neighboring values.
 for (var i=1;i<KERNEL_RADIUS;i++) {
  let upper_value=g_FFX_DNSR_Shadows_neighborhood[gtid.x][8+gtid.y-i];
  let lower_value=g_FFX_DNSR_Shadows_neighborhood[gtid.x][8+gtid.y+i];
  let weight=FFX_DNSR_Shadows_KernelWeight(f32(i));
  FFX_DNSR_Shadows_AccumulateMoments(upper_value,weight,&local_neighborhood);
  FFX_DNSR_Shadows_AccumulateMoments(lower_value,weight,&local_neighborhood);
 }

 return local_neighborhood;
}

fn FFX_DNSR_Shadows_WriteTileMetaData(gid:vec2<u32>,gtid:vec2<u32>,is_cleared:FfxDnsrBool,all_in_light:FfxDnsrBool) {
 if all(gtid==vec2(0u)) {
  let light_mask=select(FfxDnsrUint(0u),FfxDnsrUint(TILE_META_DATA_LIGHT_MASK),all_in_light);
  let clear_mask=select(FfxDnsrUint(0u),FfxDnsrUint(TILE_META_DATA_CLEAR_MASK),is_cleared);
  let mask=light_mask|clear_mask;
  FFX_DNSR_Shadows_WriteMetadata(gid.y*FFX_DNSR_Shadows_RoundedDivide(FFX_DNSR_Shadows_GetBufferDimensions().x,8u)+gid.x,mask);
 }
}

fn FFX_DNSR_Shadows_ClearTargets(did:vec2<u32>,gtid:vec2<u32>,gid:vec2<u32>,shadow_value:FfxDnsrFloat,is_shadow_receiver:bool,all_in_light:FfxDnsrBool) {
 FFX_DNSR_Shadows_WriteTileMetaData(gid,gtid,FfxDnsrBool(true),all_in_light);
 FFX_DNSR_Shadows_WriteReprojectionResults(did,shadow_value,FfxDnsrFloat(0.)); // mean, variance

 let temporal_sample_count=select(0.,1.,is_shadow_receiver);
 FFX_DNSR_Shadows_WriteMoments(did,shadow_value,FfxDnsrFloat(0.),FfxDnsrFloat(temporal_sample_count)); // mean, variance, temporal sample count
}

fn FFX_DNSR_Shadows_TileClassification(group_index:u32,gid:vec2<u32>) {
 let gtid=FFX_DNSR_Shadows_RemapLane8x8(group_index); // Make sure we can use the QuadReadAcross intrinsics to access a 2x2 region.
 let did=gid*8u+gtid;

 let receiver_depth=FFX_DNSR_Shadows_ReadReceiverDepth(did);
 let is_shadow_receiver=FFX_DNSR_Shadows_IsShadowReciever(receiver_depth);

 let skip_sky=FFX_DNSR_Shadows_ThreadGroupAllTrue(!is_shadow_receiver);
 if skip_sky {
  // We have to set all resources of the tile we skipped to sensible values as neighboring active denoiser tiles might want to read them.
  FFX_DNSR_Shadows_ClearTargets(did,gtid,gid,FfxDnsrFloat(0.),is_shadow_receiver,FfxDnsrBool(false));
  return;
 }

 let region=FFX_DNSR_Shadows_SearchSpatialRegion(gid);
 let all_in_light=region.all_in_light;
 let all_in_shadow=region.all_in_shadow;
 let shadow_value=select(FfxDnsrFloat(0.),FfxDnsrFloat(1.),all_in_light); // Either all_in_light or all_in_shadow must be true, otherwise we would not skip the tile.

 let can_skip=all_in_light|all_in_shadow;
 // We have to append the entire tile if there is a single lane that we can't skip
 let skip_tile=FFX_DNSR_Shadows_ThreadGroupAllTrueLanes(can_skip);
 if ffx_dnsr_all(skip_tile) {
  // We have to set all resources of the tile we skipped to sensible values as neighboring active denoiser tiles might want to read them.
  FFX_DNSR_Shadows_ClearTargets(did,gtid,gid,shadow_value,is_shadow_receiver,all_in_light);
  return;
 }

 // The slots whose tile is skipped as cleared, the rest not.
 FFX_DNSR_Shadows_WriteTileMetaData(gid,gtid,skip_tile,skip_tile&all_in_light);

 let surface=FFX_DNSR_Shadows_ReadSurface(did,receiver_depth);
 let depth=FFX_DNSR_Shadows_ReadDepth(surface);
 let velocity=FFX_DNSR_Shadows_GetClosestVelocity(surface,gtid,depth); // Must happen before we deactivate lanes
 let local_neighborhood=FFX_DNSR_Shadows_ComputeLocalNeighborhood(vec2<i32>(did),vec2<i32>(gtid));

 let texel_size=FFX_DNSR_Shadows_GetInvBufferDimensions();
 let uv=(vec2<f32>(did)+.5)*texel_size;
 let history_uv=uv-velocity;

 let tile_index=FFX_DNSR_Shadows_GetTileIndexFromPixelPosition(did);
 let linear_tile_index=FFX_DNSR_Shadows_LinearTileIndex(tile_index,FFX_DNSR_Shadows_GetBufferDimensions().x);

 let shadow_tile=FFX_DNSR_Shadows_ReadRaytracedShadowMask(linear_tile_index);

 var moments_m=FfxDnsrFloat(0.);
 var moments_s=FfxDnsrFloat(0.);
 var moments_count=FfxDnsrFloat(0.);
 var variance=FfxDnsrFloat(0.);
 var shadow_clamped=FfxDnsrFloat(0.);
 if is_shadow_receiver { // do not process sky pixels
  let hit_light=(shadow_tile&FfxDnsrUint(FFX_DNSR_Shadows_GetBitMaskFromPixelPosition(did)))!=FfxDnsrUint(0u);
  let shadow_current=select(FfxDnsrFloat(0.),FfxDnsrFloat(1.),hit_light);

  // Perform moments and variance calculations
  {
   let is_disoccluded=FFX_DNSR_Shadows_IsDisoccluded(did,surface,depth,velocity);
   var previous_moments=FFX_DNSR_Shadows_Moments(FfxDnsrFloat(0.),FfxDnsrFloat(0.),FfxDnsrFloat(0.)); // Can't trust previous moments on disocclusion
   if !is_disoccluded {
    previous_moments=FFX_DNSR_Shadows_ReadPreviousMomentsBuffer(history_uv);
   }

   let old_m=previous_moments.m;
   let old_s=previous_moments.s;
   let sample_count=previous_moments.count+1.;
   let new_m=old_m+(shadow_current-old_m)/sample_count;
   let new_s=old_s+(shadow_current-old_m)*(shadow_current-new_m);

   variance=select(FfxDnsrFloat(1.),new_s/(sample_count-1.),sample_count>FfxDnsrFloat(1.));
   moments_m=new_m;
   moments_s=new_s;
   moments_count=sample_count;
  }

  // Retrieve local neighborhood and reproject
  {
   let mean=local_neighborhood;
   var spatial_variance=local_neighborhood;

   spatial_variance=max(spatial_variance-mean*mean,FfxDnsrFloat(0.));

   // Compute the clamping bounding box
   let std_deviation=sqrt(spatial_variance);
   let nmin=mean-.5*std_deviation;
   let nmax=mean+.5*std_deviation;

   // Clamp reprojected sample to local neighborhood
   let shadow_previous=select(FFX_DNSR_Shadows_ReadHistory(history_uv),shadow_current,FFX_DNSR_Shadows_IsFirstFrame());

   shadow_clamped=clamp(shadow_previous,nmin,nmax);

   // Reduce history weighting
   let sigma=20.;
   let temporal_discontinuity=(shadow_previous-mean)/max(.5*std_deviation,FfxDnsrFloat(.001));
   let sample_counter_damper=exp(-temporal_discontinuity*temporal_discontinuity/sigma);
   // Downweight the same samples in the squared-deviation sum. Keeping
   // their full sum with a nearly zero count can overflow the half-float
   // variance and spread a false shadow through the spatial filters.
   moments_s*=sample_counter_damper;
   moments_count*=sample_counter_damper;

   // Boost variance on first frames
   let boosted=moments_count<FfxDnsrFloat(16.);
   let variance_boost=max(16.-moments_count,FfxDnsrFloat(1.));
   variance=select(variance,max(variance,spatial_variance)*variance_boost,boosted);
  }

  // Perform the temporal blend
  let history_weight=sqrt(max(8.-moments_count,FfxDnsrFloat(0.))/8.);
  shadow_clamped=mix(shadow_clamped,shadow_current,mix(FfxDnsrFloat(.05),FfxDnsrFloat(1.),history_weight));
 }

 // Output the results of the temporal pass, the skipped slots' as
 // upstream's skip writes them.
 let skipped_count=select(0.,1.,is_shadow_receiver);
 FFX_DNSR_Shadows_WriteReprojectionResults(did,select(shadow_clamped,shadow_value,skip_tile),select(variance,FfxDnsrFloat(0.),skip_tile));
 FFX_DNSR_Shadows_WriteMoments(did,select(moments_m,shadow_value,skip_tile),select(moments_s,FfxDnsrFloat(0.),skip_tile),select(moments_count,FfxDnsrFloat(skipped_count),skip_tile));
}
