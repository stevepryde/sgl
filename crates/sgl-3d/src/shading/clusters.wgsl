// A view's clusters: which scene lights and decals reach each part of it
// (view::clusters), and the lookup of the cluster that holds a point. Reads
// `view` and `clusters`. Rust mirror of ClusterGrid: shading/clusters.rs.
//
// The lookup is Bevy 9d12036's
// crates/bevy_pbr/src/render/clustered_forward.wesl (view_z_to_z_slice,
// view_fragment_cluster_index, fragment_cluster_index,
// unpack_clusterable_object_index_ranges, get_clusterable_object_id), MIT OR
// Apache-2.0 (src/LICENSE-bevy.txt), with one range for point, spot and
// rectangle lights, split into live and baked lights, then the decals, as
// Bevy's clusterable objects share one list, and the grid read from the
// bound clusters.
// A view's cluster grid: Bevy's cluster_dimensions and cluster_factors; or
// a world-space grid of cubic cells (view::clusters's WorldGrid), which a
// dynamic GI probe ray's hit takes, as Godot's SDFGI bins its probes' lights
// in a world-space grid (practice only).
struct ClusterGrid {
 // Clusters along x, y and z.
 dimensions:vec3<u32>,
 // How a point finds its cluster: CLUSTER_PERSPECTIVE, CLUSTER_ORTHOGRAPHIC
 // or CLUSTER_WORLD.
 kind:u32,
 // A view's: clusters per pixel along x and y, then the z slicing's factors
 // (Bevy's calculate_cluster_factors). A world grid's: its cells' origin,
 // then one over their side.
 factors:vec4<f32>,
}
const CLUSTER_PERSPECTIVE:u32=0u;
const CLUSTER_ORTHOGRAPHIC:u32=1u;
// A world-space grid: its cells, x fastest, then one cluster for a point
// outside them, which lists every light and decal that reaches their box.
const CLUSTER_WORLD:u32=2u;
// A view's clusters. `data` holds, for each cluster in grid order, a header
// of CLUSTER_HEADER_WORDS: the offset in `data` of its first item, then its
// live lights', baked lights' and decals' counts; then the clusters' items,
// each cluster's live lights, its baked lights, then its decals. A probe
// capture's or a ray hit's grid is one cluster holding its culled lists.
struct Clusters {
 grid:ClusterGrid,
 data:array<u32>,
}
const CLUSTER_HEADER_WORDS:u32=4u;
// The most lights and decals a cluster lists (shading::clusters::
// CLUSTER_MOST_ITEMS), which view::clusters packs no more than.
const CLUSTER_MOST_ITEMS:u32=8192u;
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
fn cluster_view_z_to_z_slice(view_z:f32)->u32 {
 let grid=clusters.grid;
 var z_slice=0u;
 if grid.kind==CLUSTER_ORTHOGRAPHIC {
  z_slice=u32(floor((view_z-grid.factors.z)*grid.factors.w));
 } else {
  // -view_z keeps the logarithm's argument positive.
  z_slice=u32(log(-view_z)*grid.factors.z-grid.factors.w+1.);
 }
 // The last slice ends at the farthest light or decal; anything beyond is
 // in it.
 return min(z_slice,grid.dimensions.z-1u);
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
// The cluster of a point at `position` seen at the view's `pixel`; a world
// grid's ignores the pixel.
fn cluster_index(position:vec3<f32>,pixel:vec2<f32>)->u32 {
 let grid=clusters.grid;
 if grid.kind==CLUSTER_WORLD {
  return cluster_world_index(position);
 }
 let view_z=(view.view*vec4(position,1.)).z;
 let xy=vec2<u32>(floor(pixel*grid.factors.xy));
 let z_slice=cluster_view_z_to_z_slice(view_z);
 let index=(xy.y*grid.dimensions.x+xy.x)*grid.dimensions.z+z_slice;
 // Bounds the read for a point outside the grid.
 return min(index,grid.dimensions.x*grid.dimensions.y*grid.dimensions.z-1u);
}
// The lights and decals that reach a point at `position`, seen at the
// view's `pixel`: at most CLUSTER_MOST_ITEMS of them, all within
// clusters.data, so a loop over them ends whatever the header says.
fn cluster_range(position:vec3<f32>,pixel:vec2<f32>)->ClusterRange {
 let at=cluster_index(position,pixel)*CLUSTER_HEADER_WORDS;
 let length=arrayLength(&clusters.data);
 let first=min(clusters.data[at],length);
 let room=min(length-first,CLUSTER_MOST_ITEMS);
 let live=min(clusters.data[at+1u],room);
 let baked=min(clusters.data[at+2u],room-live);
 return ClusterRange(first,live,baked,min(clusters.data[at+3u],room-live-baked));
}
// The light or decal index at `at` in clusters.data.
fn cluster_item(at:u32)->u32 {
 return clusters.data[at];
}
