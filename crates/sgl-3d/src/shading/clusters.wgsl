// A view's clusters: which scene lights and decals reach each part of it
// (view::clusters), and the lookup of the cluster that holds a point. Reads
// `view` and `clusters`. Rust mirror of ClusterGrid and the layout's
// constants: shading/clusters.rs.
//
// A camera's clusters are its screen's tiles of CLUSTER_TILE_SIZE pixels,
// which the light culling stage fills on the GPU from the camera's depth
// (stages/light_culling.wgsl), after Wicked Engine 4323a33's tiled culling
// (shaders/lightCullingCS.hlsl, MIT, src/LICENSE-wicked.txt): each tile
// holds two lists, the lights and decals that reach its frustum, and those
// of them that also reach its opaque pixels' depths, Harada's 2.5D culling
// (Harada, McKee and Yang, "Forward+", SIGGRAPH Asia 2012). Wicked's
// shading takes the second list in an opaque pass and the first in a
// transparent one; here the lookup chooses by the point itself: the second
// where the point's depth falls in a slice of the tile that holds an opaque
// pixel, which holds every light and decal reaching any point there, and
// the first anywhere else, in front of the opaque surfaces (blended draws,
// the fog's froxels) or behind them (a froxel a neighbouring column reads).
// A probe capture's or a ray hit's clusters are one list.
//
// A world-space grid of cubic cells (view::clusters's WorldGrid), which a
// dynamic GI probe ray's hit takes, as Godot's SDFGI bins its probes' lights
// in a world-space grid (practice only).
struct ClusterGrid {
 // A camera's tiles along x and y, or a world grid's cells along x, y and
 // z; 1 along an axis the clusters do not split.
 dimensions:vec3<u32>,
 // How a point finds its cluster: CLUSTER_LIST, CLUSTER_TILES or
 // CLUSTER_WORLD.
 kind:u32,
 // A world grid's cells' origin, then one over their side; zero otherwise.
 factors:vec4<f32>,
}
// One cluster, whatever the point: data's first header.
const CLUSTER_LIST:u32=0u;
// A camera's tiles (stages/light_culling.wgsl).
const CLUSTER_TILES:u32=1u;
// A world-space grid: its cells, x fastest, then one cluster for a point
// outside them, which lists every light and decal that reaches their box.
const CLUSTER_WORLD:u32=2u;
// A view's clusters. `data` holds, for a list or a world grid, each
// cluster's header of CLUSTER_HEADER_WORDS in grid order: the offset in
// `data` of its first item, then its live lights', baked lights' and
// decals' counts; then the clusters' items, each cluster's live lights,
// its baked lights, then its decals.
//
// A camera's tiles hold, from data's start: the header of the view's
// candidates, every light and decal its frustum may hold (live lights,
// baked lights, then decals), whose first item is CLUSTER_HEADER_WORDS; the
// candidates; each tile's CLUSTER_TILE_WORDS, row by row: the header of
// its depth-masked list, the header of its frustum list, the view depth
// where its slices begin, the slices per metre (both as f32 bits) and the
// slices holding an opaque pixel, bit s for slice s; then the tiles'
// items. A tile whose lists did not fit takes the candidates for both.
struct Clusters {
 grid:ClusterGrid,
 data:array<u32>,
}
const CLUSTER_HEADER_WORDS:u32=4u;
// The most lights and decals a cluster lists (shading::clusters::
// CLUSTER_MOST_ITEMS), which view::clusters packs no more than, and a
// camera's candidates number no more than.
const CLUSTER_MOST_ITEMS:u32=8192u;
// A camera's tiles' side in pixels (shading::clusters::CLUSTER_TILE_SIZE).
const CLUSTER_TILE_SIZE:u32=32u;
// The words of a camera's tile in Clusters::data.
const CLUSTER_TILE_WORDS:u32=12u;
const CLUSTER_TILE_SLICE_START:u32=8u;
const CLUSTER_TILE_SLICE_SCALE:u32=9u;
const CLUSTER_TILE_OCCUPANCY:u32=10u;
const CLUSTER_TILE_SPARE:u32=11u;
// The depth slices of a camera's tile, the bits of its occupancy word.
const CLUSTER_TILE_SLICES:u32=32u;
// What reaches one cluster: items `first` onwards in clusters.data, `live`
// lights that every receiver takes, then `baked` lights that only receivers
// without baked lighting take (takes_baked_lights in baked_lighting.wgsl),
// as Godot's BAKE_STATIC lights skip lightmapped instances, then `decals`.
struct ClusterRange {
 first:u32,
 live:u32,
 baked:u32,
 decals:u32,
}
// The cluster of a world grid that holds a point at `position`: its cell,
// or the cluster after them where it lies outside them (or is not a
// number).
fn cluster_world_index(position:vec3<f32>)->u32 {
 let grid=clusters.grid;
 let cell=floor((position-grid.factors.xyz)*grid.factors.w);
 if all(cell>=vec3(0.)) && all(cell<vec3<f32>(grid.dimensions)) {
  let at=vec3<u32>(cell);
  return (at.z*grid.dimensions.y+at.y)*grid.dimensions.x+at.x;
 }
 return grid.dimensions.x*grid.dimensions.y*grid.dimensions.z;
}
// The range of the header at `at` in clusters.data: at most
// CLUSTER_MOST_ITEMS items, all within clusters.data, so a loop over them
// ends whatever the header says; none for a header past its end.
fn cluster_header_range(at:u32)->ClusterRange {
 let length=arrayLength(&clusters.data);
 if at>=length || length-at<CLUSTER_HEADER_WORDS {
  return ClusterRange(0u,0u,0u,0u);
 }
 let first=min(clusters.data[at],length);
 let room=min(length-first,CLUSTER_MOST_ITEMS);
 let live=min(clusters.data[at+1u],room);
 let baked=min(clusters.data[at+2u],room-live);
 return ClusterRange(first,live,baked,min(clusters.data[at+3u],room-live-baked));
}
// Where a camera's tiles' words begin: after the candidates.
fn cluster_tiles_start()->u32 {
 let candidates=cluster_header_range(0u);
 return candidates.first+candidates.live+candidates.baked+candidates.decals;
}
// The lights and decals that reach a point at `position`, seen at a
// camera's `pixel`: its tile's depth-masked list where its view depth falls
// in a slice holding an opaque pixel, else the tile's frustum list.
fn cluster_tile_range(position:vec3<f32>,pixel:vec2<f32>)->ClusterRange {
 let grid=clusters.grid;
 let tile=min(vec2<u32>(max(pixel,vec2(0.))/f32(CLUSTER_TILE_SIZE)),max(grid.dimensions.xy,vec2(1u))-vec2(1u));
 let at=cluster_tiles_start()+(tile.y*grid.dimensions.x+tile.x)*CLUSTER_TILE_WORDS;
 let length=arrayLength(&clusters.data);
 if at>=length || length-at<CLUSTER_TILE_WORDS {
  return ClusterRange(0u,0u,0u,0u);
 }
 let depth=-(view.view*vec4(position,1.)).z;
 let slice=(depth-bitcast<f32>(clusters.data[at+CLUSTER_TILE_SLICE_START]))*bitcast<f32>(clusters.data[at+CLUSTER_TILE_SLICE_SCALE]);
 // A point that is not a number takes the frustum list.
 let occupied=slice>=0. && slice<f32(CLUSTER_TILE_SLICES)
  && ((clusters.data[at+CLUSTER_TILE_OCCUPANCY]>>u32(slice))&1u)!=0u;
 return cluster_header_range(at+select(CLUSTER_HEADER_WORDS,0u,occupied));
}
// The lights and decals that reach a point at `position`, seen at the
// view's `pixel` (ignored but by a camera's tiles): at most
// CLUSTER_MOST_ITEMS of them, all within clusters.data, so a loop over them
// ends whatever the header says.
fn cluster_range(position:vec3<f32>,pixel:vec2<f32>)->ClusterRange {
 let grid=clusters.grid;
 if grid.kind==CLUSTER_TILES {
  return cluster_tile_range(position,pixel);
 }
 if grid.kind==CLUSTER_WORLD {
  return cluster_header_range(cluster_world_index(position)*CLUSTER_HEADER_WORDS);
 }
 return cluster_header_range(0u);
}
// The light or decal index at `at` in clusters.data.
fn cluster_item(at:u32)->u32 {
 return clusters.data[at];
}
