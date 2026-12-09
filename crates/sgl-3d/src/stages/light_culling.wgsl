// Light culling: a camera's tiles of CLUSTER_TILE_SIZE pixels (clusters.wgsl),
// each listing the candidates (every light and decal whose bounds reach the
// camera's frustum, view::clusters) that reach it. One workgroup a tile, an
// invocation a square of CULL_GRANULARITY pixels a side, as Wicked's.
// Ported from Wicked Engine 4323a33's tiled light
// culling (shaders/lightCullingCS.hlsl, MIT, src/LICENSE-wicked.txt): the
// tile's nearest and farthest opaque depth from the camera's depth, the 32
// equal slices between them that hold an opaque pixel (its ADVANCED 2.5D
// mask, after Harada, McKee and Yang's Forward+, SIGGRAPH Asia 2012), and
// each candidate tested against the tile's frustum, for its first list
// (Wicked's transparent list), and against the box about the tile's
// frustum between those depths and the occupied slices, for its second
// (Wicked's opaque list).
//
// Where it differs from Wicked, and why:
// - Each tile writes lists of indices, in clusters.wgsl's contract (live
//   lights, baked lights, then decals), where Wicked writes a bit for each
//   of the frame's at most 256 entities: a scene's candidates number up to
//   CLUSTER_MOST_ITEMS. The bits are kept in the workgroup, counted word by
//   word and written in the candidates' order where one atomic add
//   on the frame's allocator places the tile's two lists; a tile they do
//   not fit takes the candidates whole for both.
// - The frustum list has no far plane, where Wicked's ends at the tile's
//   farthest depth: the fog's froxel columns are read as deep as the
//   columns beside them (D-179), past their own tile's farthest pixel.
// - A tile's planes are widened by CULL_GUARD_PIXELS and take the frame's
//   jitter off its raster pixels, so the frustum holds every point a pixel
//   of the tile shades.
// - A spot's sphere is the smaller of its range's and Wicked's sphere about
//   its cone (view/clusters/volumes.rs light_sphere), and its second list
//   also takes Wronski's cone test ("Cull that cone", 2016) against the
//   sphere about the tile's box; a rectangle's leaves a box behind its
//   face. Wicked tests a spot by its cone's sphere alone and a rectangle by
//   its range.
// - A decal is its own box (the separating axis test of two boxes,
//   Gottschalk, Lin and Manocha's OBBTree; Ericson, Real-Time Collision
//   Detection 4.4.1, 5.2.3), against each plane of the tile's frustum and
//   against its box, where Wicked tests a sphere about it against the
//   frustum and the tile's box in the decal's space against its unit box.
// - A tile's slices span its opaque depths in view depth, a little past the
//   farthest so it lies within the last, and the tile keeps where they
//   begin and their scale, so the lookup finds a point's slice as the
//   culling does (clusters.wgsl cluster_tile_range).
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var<storage,read> lights:array<Light>;
@group(0) @binding(3) var<storage,read> decals:array<Decal>;
@group(0) @binding(4) var<storage,read_write> clusters:Clusters;
// The tiles' items placed so far this pass, cleared before it.
@group(0) @binding(5) var<storage,read_write> allocated:atomic<u32>;

// The invocations along a side of a tile's workgroup, and the pixels along
// a side of the square each takes (Wicked's TILED_CULLING_THREADSIZE and
// TILED_CULLING_GRANULARITY): a few atomics and fewer, cheaper barriers a
// tile, where an invocation a pixel cost the tile's setup more than its
// tests.
const CULL_SIDE:u32=8u;
const CULL_GRANULARITY:u32=CLUSTER_TILE_SIZE/CULL_SIDE;
const CULL_PIXELS:u32=CULL_GRANULARITY*CULL_GRANULARITY;
const CULL_THREADS:u32=CULL_SIDE*CULL_SIDE;
// Words of a tile's bits, one a candidate.
const CULL_WORDS:u32=CLUSTER_MOST_ITEMS/32u;
// Rounds of the candidate walk, each invocation testing one candidate a
// round: CLUSTER_MOST_ITEMS in all (AR-12).
const CULL_ROUNDS:u32=CLUSTER_MOST_ITEMS/CULL_THREADS;
// Pixels a tile's frustum is widened by on each side: a point a pixel
// shades lies on its ray, within the tile, and a froxel's sample within
// a pixel of it.
const CULL_GUARD_PIXELS:f32=1.;
// The share of its farthest opaque depth a tile's slices reach past it, so
// a point there, its depth found from its position rather than the depth
// target, lies within the last slice: depth's f32 rounding is a few
// millionths.
const CULL_SLICE_SPARE:f32=1e-5;
// A candidate's bounds are widened by this share of its distance and size,
// against the view transform's rounding: a millimetre at 100 m.
const CULL_MARGIN:f32=1e-5;
// No room for a tile's lists.
const CULL_UNPLACED:u32=0xffffffffu;

var<workgroup> nearest:atomic<u32>;
var<workgroup> farthest:atomic<u32>;
var<workgroup> occupied:atomic<u32>;
// The candidates that reach the tile's box and slices, and its frustum.
var<workgroup> masked_bits:array<atomic<u32>,CULL_WORDS>;
var<workgroup> frustum_bits:array<atomic<u32>,CULL_WORDS>;
// The two's bits in the words before each word.
var<workgroup> masked_sums:array<u32,CULL_WORDS>;
var<workgroup> frustum_sums:array<u32,CULL_WORDS>;
// Where the tile's two lists begin in clusters.data, or CULL_UNPLACED.
var<workgroup> masked_start:u32;
var<workgroup> frustum_start:u32;

// The unjittered device position of the raster pixel position `pixel`.
fn cull_ndc(pixel:vec2<f32>)->vec2<f32> {
 let raster=vec2(pixel.x/view.viewport.x*2.-1.,1.-pixel.y/view.viewport.y*2.);
 // Raster offsets clip xy by 2 jitter w (vertex.wgsl).
 return raster-2.*view.jitter;
}
// The view-space point at device position `ndc` and view depth `distance`
// under the view's projection, which has no skew and whose w is
// independent of x and y (perspective or orthographic, offset or clipped
// at an oblique near plane, whose z row alone differs).
fn cull_view_point(ndc:vec2<f32>,distance:f32)->vec3<f32> {
 let p=view.projection;
 let z=-distance;
 let w=p[2][3]*z+p[3][3];
 return vec3((ndc.x*w-p[2][0]*z-p[3][0])/p[0][0],(ndc.y*w-p[2][1]*z-p[3][1])/p[1][1],z);
}
// The view-space plane of the points whose device x (`axis` 0) or y (1)
// is at least `at` (`sign` 1) or at most `at` (-1), normalised: Gribb and
// Hartmann's planes from the projection's rows.
fn cull_plane(axis:u32,at:f32,sign:f32)->vec4<f32> {
 let p=view.projection;
 let row=vec4(p[0][axis],p[1][axis],p[2][axis],p[3][axis]);
 let w=vec4(p[0][3],p[1][3],p[2][3],p[3][3]);
 let plane=sign*(row-at*w);
 return plane/length(plane.xyz);
}
// A tile's frustum, its box between its slices' ends and its slices.
struct CullTile {
 planes:array<vec4<f32>,4>,
 // Whether it holds an opaque pixel; the box and slices are its.
 opaque:bool,
 box_center:vec3<f32>,
 box_half:vec3<f32>,
 near:f32,
 scale:f32,
 occupancy:u32,
}
// What a candidate reaches: the tile's frustum, and its box and slices.
struct CullReach {
 frustum:bool,
 masked:bool,
}
// The slices from view depth `low` to `high`, as bits.
fn cull_slices(tile:CullTile,low:f32,high:f32)->u32 {
 let first=(low-tile.near)*tile.scale;
 let last=(high-tile.near)*tile.scale;
 let slices=f32(CLUSTER_TILE_SLICES);
 if last<0. || first>=slices {
  return 0u;
 }
 let begin=u32(clamp(first,0.,slices-1.));
 let end=u32(clamp(last,0.,slices-1.));
 return (0xffffffffu>>(CLUSTER_TILE_SLICES-1u-(end-begin)))<<begin;
}
// Whether a view-space sphere reaches the tile's frustum.
fn cull_sphere_frustum(tile:CullTile,center:vec3<f32>,radius:f32)->bool {
 var inside=true;
 for(var plane=0u;plane<4u;plane++) {
  inside=inside && dot(tile.planes[plane].xyz,center)+tile.planes[plane].w>-radius;
 }
 return inside;
}
// Whether a view-space sphere reaches the tile's box and an occupied slice
// (Wicked's SphereIntersectsAABB and ConstructEntityMask).
fn cull_sphere_box(tile:CullTile,center:vec3<f32>,radius:f32)->bool {
 let outside=max(abs(center-tile.box_center)-tile.box_half,vec3(0.));
 return tile.opaque && dot(outside,outside)<=radius*radius
  && (cull_slices(tile,-center.z-radius,-center.z+radius)&tile.occupancy)!=0u;
}
// A light's reach: its sphere (view/clusters/volumes.rs light_sphere) in
// the frustum, and in the box and slices, where a spot's cone reaches the
// sphere about the box and a rectangle's face does not turn its back on
// the box. A light past the scene's records is listed.
fn cull_light(tile:CullTile,index:u32)->CullReach {
 if index>=arrayLength(&lights) {
  return CullReach(true,true);
 }
 let light=lights[index];
 let spot=light.shape==LIGHT_PUNCTUAL && light.spot_scale>0.;
 // Filament's spot offset is -cos(outer) times its scale.
 let outer_cos=select(0.,-light.spot_offset/max(light.spot_scale,1e-30),spot);
 var center=light.position;
 var radius=light.range;
 let cone_radius=.5*light.range/(outer_cos*outer_cos);
 if spot && cone_radius<light.range {
  center+=light.direction*cone_radius;
  radius=cone_radius;
 }
 let view_center=(view.view*vec4(center,1.)).xyz;
 radius+=CULL_MARGIN*(length(view_center)+radius);
 if !cull_sphere_frustum(tile,view_center,radius) {
  return CullReach(false,false);
 }
 var masked=cull_sphere_box(tile,view_center,radius);
 let apex=(view.view*vec4(light.position,1.)).xyz;
 let axis=(view.view*vec4(light.direction,0.)).xyz;
 let box_radius=length(tile.box_half);
 let toward=tile.box_center-apex;
 let along=dot(toward,axis);
 if masked && spot {
  // Wronski's cone against the box's sphere.
  let outer_sin=sqrt(max(1.-outer_cos*outer_cos,0.));
  let closest=outer_cos*sqrt(max(dot(toward,toward)-along*along,0.))-along*outer_sin;
  masked=closest<=box_radius && along<=box_radius+light.range && along>=-box_radius;
 }
 if masked && light.shape==LIGHT_RECT {
  // The box lies wholly behind the face where its nearest corner does.
  masked=along+dot(abs(axis),tile.box_half)>0.;
 }
 return CullReach(true,masked);
}
// Whether `axis` separates the tile's box from a view-space box about
// `center` with half extents `axes` (a column an axis): the boxes'
// projections on it do not overlap. Any length of `axis` gives the same
// answer, and a zero one separates nothing.
fn cull_separates(tile:CullTile,center:vec3<f32>,axes:mat3x3<f32>,axis:vec3<f32>)->bool {
 let reach=dot(tile.box_half,abs(axis))+abs(dot(axes[0],axis))+abs(dot(axes[1],axis))+abs(dot(axes[2],axis));
 return abs(dot(center-tile.box_center,axis))>reach;
}
// A decal's reach: its box in the frustum, each plane's half-space
// reaching it, and in the tile's box, no axis of either nor any cross
// product of an axis of each separating them, and in an occupied slice. A
// decal past the scene's records is listed.
fn cull_decal(tile:CullTile,index:u32)->CullReach {
 if index>=arrayLength(&decals) {
  return CullReach(true,true);
 }
 let decal=decals[index];
 // Its decal space (shading/decals.rs DecalRecord::new): x and z across
 // the box from 0 to 1, y over its half height, along its unit axes.
 let rows=transpose(decal.decal_from_world);
 let scales=vec3(dot(rows[0].xyz,decal.x_axis),dot(rows[1].xyz,decal.y_axis),dot(rows[2].xyz,decal.z_axis));
 let local_center=(vec3(.5,0.,.5)-vec3(rows[0].w,rows[1].w,rows[2].w))/scales;
 let world_center=decal.x_axis*local_center.x+decal.y_axis*local_center.y+decal.z_axis*local_center.z;
 let extents=vec3(.5,1.,.5)/scales;
 let to_view=mat3x3(view.view[0].xyz,view.view[1].xyz,view.view[2].xyz);
 let center=(view.view*vec4(world_center,1.)).xyz;
 let padded=extents+CULL_MARGIN*(length(center)+max(max(extents.x,extents.y),extents.z));
 var axes=mat3x3(to_view*decal.x_axis*padded.x,to_view*decal.y_axis*padded.y,to_view*decal.z_axis*padded.z);
 var inside=true;
 for(var plane=0u;plane<4u;plane++) {
  let normal=tile.planes[plane].xyz;
  let extent=abs(dot(axes[0],normal))+abs(dot(axes[1],normal))+abs(dot(axes[2],normal));
  inside=inside && dot(normal,center)+tile.planes[plane].w>-extent;
 }
 if !inside {
  return CullReach(false,false);
 }
 let depth_extent=abs(axes[0].z)+abs(axes[1].z)+abs(axes[2].z);
 if !tile.opaque || (cull_slices(tile,-center.z-depth_extent,-center.z+depth_extent)&tile.occupancy)==0u {
  return CullReach(true,false);
 }
 var overlaps=true;
 for(var axis=0u;axis<3u;axis++) {
  var along=vec3(0.);
  along[axis]=1.;
  overlaps=overlaps && !cull_separates(tile,center,axes,along) && !cull_separates(tile,center,axes,axes[axis]);
  for(var other=0u;other<3u;other++) {
   // Edge pairs. A pair near parallel is left out, which can only keep
   // the decal: its face axes already test that direction.
   let edge=cross(along,normalize(axes[other]));
   if dot(edge,edge)>1e-6 {
    overlaps=overlaps && !cull_separates(tile,center,axes,edge);
   }
  }
 }
 return CullReach(true,overlaps);
}
// The candidates the tile's frustum list (`frustum`) or masked list holds
// before candidate `at`, of `count`, of `total`: the bits of the words
// before its word and its word's bits below it.
fn cull_before(frustum:bool,at:u32,count:u32,total:u32)->u32 {
 if at>=count {
  return total;
 }
 let word=at/32u;
 let bits=select(atomicLoad(&masked_bits[word]),atomicLoad(&frustum_bits[word]),frustum);
 let sum=select(masked_sums[word],frustum_sums[word],frustum);
 return sum+countOneBits(bits&((1u<<(at%32u))-1u));
}
// The header of a list starting at `first`, from the bits before each of
// its kinds' ends (`ends`: the live lights', the lights', every candidate's).
fn cull_header(at:u32,first:u32,ends:vec3<u32>) {
 clusters.data[at]=first;
 clusters.data[at+1u]=ends.x;
 clusters.data[at+2u]=ends.y-ends.x;
 clusters.data[at+3u]=ends.z-ends.y;
}
// The items of a tile's word `word` of `bits`, from `at` on.
fn cull_write(candidates:u32,word:u32,bits:u32,at:u32) {
 var remaining=bits;
 var to=at;
 for(var bit=0u;bit<32u;bit++) {
  if remaining==0u {
   break;
  }
  clusters.data[to]=clusters.data[candidates+word*32u+firstTrailingBit(remaining)];
  to++;
  remaining&=remaining-1u;
 }
}
@compute @workgroup_size(CULL_SIDE,CULL_SIDE,1)
fn cull(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>,@builtin(local_invocation_index) index:u32) {
 for(var word=index;word<CULL_WORDS;word+=CULL_THREADS) {
  atomicStore(&masked_bits[word],0u);
  atomicStore(&frustum_bits[word],0u);
 }
 if index==0u {
  atomicStore(&nearest,bitcast<u32>(SCENE_DEPTH_FAR));
  atomicStore(&farthest,0u);
  atomicStore(&occupied,0u);
 }
 workgroupBarrier();
 // This invocation's pixels' view depths, -1 at the sky and outside the
 // render, and the nearest and farthest of them.
 var distances:array<f32,CULL_PIXELS>;
 var low=SCENE_DEPTH_FAR;
 var high=0.;
 for(var at=0u;at<CULL_PIXELS;at++) {
  let pixel=group.xy*CLUSTER_TILE_SIZE+local.xy*CULL_GRANULARITY+vec2(at%CULL_GRANULARITY,at/CULL_GRANULARITY);
  distances[at]=-1.;
  if all(pixel<textureDimensions(depth)) && all(vec2<f32>(pixel)<view.viewport) {
   let z=textureLoad(depth,pixel,0);
   let ndc=cull_ndc(vec2<f32>(pixel)+.5);
   let distance=projected_view_depth(view.projection,z,view_oblique_depth(view.projection,ndc));
   if distance>=0. && distance<SCENE_DEPTH_FAR {
    distances[at]=distance;
    low=min(low,distance);
    high=max(high,distance);
   }
  }
 }
 if low<SCENE_DEPTH_FAR {
  // Positive floats order as their bits.
  atomicMin(&nearest,bitcast<u32>(low));
  atomicMax(&farthest,bitcast<u32>(high));
 }
 workgroupBarrier();
 var tile:CullTile;
 let near=bitcast<f32>(atomicLoad(&nearest));
 let far=bitcast<f32>(atomicLoad(&farthest));
 tile.opaque=near<SCENE_DEPTH_FAR;
 let spare=far*CULL_SLICE_SPARE+1e-6;
 tile.near=select(0.,max(near-spare,0.),tile.opaque);
 let extent=select(1.,far+spare-tile.near,tile.opaque);
 tile.scale=select(0.,f32(CLUSTER_TILE_SLICES)/extent,tile.opaque);
 var slices=0u;
 for(var at=0u;at<CULL_PIXELS;at++) {
  if distances[at]>=0. {
   slices|=1u<<min(u32((distances[at]-tile.near)*tile.scale),CLUSTER_TILE_SLICES-1u);
  }
 }
 if slices!=0u {
  atomicOr(&occupied,slices);
 }
 // The frustum of the tile's pixels, widened by the guard, and the box
 // about it between its slices' ends.
 let side=f32(CLUSTER_TILE_SIZE);
 let low_ndc=cull_ndc(vec2<f32>(group.xy)*side-CULL_GUARD_PIXELS);
 let high_ndc=cull_ndc((vec2<f32>(group.xy)+1.)*side+CULL_GUARD_PIXELS);
 tile.planes[0]=cull_plane(0u,low_ndc.x,1.);
 tile.planes[1]=cull_plane(0u,high_ndc.x,-1.);
 tile.planes[2]=cull_plane(1u,high_ndc.y,1.);
 tile.planes[3]=cull_plane(1u,low_ndc.y,-1.);
 var box_low=vec3(3.4e38);
 var box_high=vec3(-3.4e38);
 for(var corner=0u;corner<8u;corner++) {
  let ndc=vec2(select(low_ndc.x,high_ndc.x,(corner&1u)!=0u),select(low_ndc.y,high_ndc.y,(corner&2u)!=0u));
  let point=cull_view_point(ndc,select(tile.near,tile.near+extent,(corner&4u)!=0u));
  box_low=min(box_low,point);
  box_high=max(box_high,point);
 }
 tile.box_center=(box_low+box_high)*.5;
 tile.box_half=(box_high-box_low)*.5;
 workgroupBarrier();
 tile.occupancy=atomicLoad(&occupied);
 // Each invocation tests every CULL_THREADS-th candidate.
 let candidates=cluster_header_range(0u);
 let live_end=candidates.live;
 let lights_end=live_end+candidates.baked;
 let count=lights_end+candidates.decals;
 for(var round=0u;round<CULL_ROUNDS;round++) {
  let at=round*CULL_THREADS+index;
  if at>=count {
   break;
  }
  let item=clusters.data[candidates.first+at];
  var reach:CullReach;
  if at<lights_end {
   reach=cull_light(tile,item);
  } else {
   reach=cull_decal(tile,item);
  }
  if reach.frustum {
   atomicOr(&frustum_bits[at/32u],1u<<(at%32u));
  }
  if reach.masked && reach.frustum {
   atomicOr(&masked_bits[at/32u],1u<<(at%32u));
  }
 }
 workgroupBarrier();
 // The candidates' words, and the bits before each.
 let words=(count+31u)/32u;
 if index==0u {
  var masked_count=0u;
  var frustum_count=0u;
  for(var word=0u;word<CULL_WORDS;word++) {
   if word>=words {
    break;
   }
   masked_sums[word]=masked_count;
   frustum_sums[word]=frustum_count;
   masked_count+=countOneBits(atomicLoad(&masked_bits[word]));
   frustum_count+=countOneBits(atomicLoad(&frustum_bits[word]));
  }
  let grid=clusters.grid;
  let tiles_start=cluster_tiles_start();
  let header=tiles_start+(group.y*grid.dimensions.x+group.x)*CLUSTER_TILE_WORDS;
  let items_start=tiles_start+grid.dimensions.x*grid.dimensions.y*CLUSTER_TILE_WORDS;
  let length=arrayLength(&clusters.data);
  let total=masked_count+frustum_count;
  let room=select(0u,length-items_start,length>items_start);
  var start=CULL_UNPLACED;
  if total==0u {
   start=items_start;
  } else {
   let at=atomicAdd(&allocated,total);
   if at<=room && total<=room-at {
    start=items_start+at;
   }
  }
  masked_start=start;
  frustum_start=select(start+masked_count,CULL_UNPLACED,start==CULL_UNPLACED);
  if header<length && length-header>=CLUSTER_TILE_WORDS {
   if start==CULL_UNPLACED {
    // No room: the candidates for both lists, and no slice occupied.
    let ends=vec3(live_end,lights_end,count);
    cull_header(header,candidates.first,ends);
    cull_header(header+CLUSTER_HEADER_WORDS,candidates.first,ends);
    clusters.data[header+CLUSTER_TILE_OCCUPANCY]=0u;
   } else {
    cull_header(header,start,vec3(cull_before(false,live_end,count,masked_count),cull_before(false,lights_end,count,masked_count),masked_count));
    cull_header(header+CLUSTER_HEADER_WORDS,start+masked_count,vec3(cull_before(true,live_end,count,frustum_count),cull_before(true,lights_end,count,frustum_count),frustum_count));
    clusters.data[header+CLUSTER_TILE_OCCUPANCY]=tile.occupancy;
   }
   clusters.data[header+CLUSTER_TILE_SLICE_START]=bitcast<u32>(tile.near);
   clusters.data[header+CLUSTER_TILE_SLICE_SCALE]=bitcast<u32>(tile.scale);
   clusters.data[header+CLUSTER_TILE_SPARE]=0u;
  }
 }
 workgroupBarrier();
 let masked_at=masked_start;
 let frustum_at=frustum_start;
 if masked_at!=CULL_UNPLACED {
  for(var word=index;word<CULL_WORDS;word+=CULL_THREADS) {
   if word>=words {
    break;
   }
   cull_write(candidates.first,word,atomicLoad(&masked_bits[word]),masked_at+masked_sums[word]);
   cull_write(candidates.first,word,atomicLoad(&frustum_bits[word]),frustum_at+frustum_sums[word]);
  }
 }
}
