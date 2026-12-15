// Classifies the tracing grid for world-space reflection rays: AMD
// FidelityFX SDK 1.1.4 (revision c6efa6bf7f2027b3ec94f28578bb5965eabb9e55,
// MIT, see LICENSE-amd-fidelityfx.txt), SSSR's ClassifyTiles
// (sdk/include/FidelityFX/gpu/sssr/ffx_sssr_classify_tiles.h) and
// PrepareIndirectArgs (ffx_sssr_prepare_indirect_args.h), dispatched as
// sdk/src/components/sssr/ffx_sssr.cpp 684–687 dispatches them: a workgroup a
// tile of tracing pixels, each deciding whether its receiver needs a ray,
// the rays compacted into the ray list with one count increment a
// workgroup, and the trace's indirect arguments from the count. Modified:
// translated to WGSL; workgroup atomics in place of wave intrinsics; one
// ray a tracing pixel (the trace already runs at a reduced resolution), so
// no samples per quad, no variance-guided tracing and no environment
// fallback, which composition supplies; a pixel needs a ray where
// world_trace_ray would trace one (its jittered receiver traced, its
// fallback taking a share of it, as composition gives the fallback what
// the screen-space method's confidence times the roughness fade leaves,
// not under a blended receiver); every
// pixel's trace targets start as a miss, which the trace overwrites where
// it traces, as ClassifyTiles stores every pixel's result; the ray list is
// a texture and its count reaches the trace through WorldParams (world.rs),
// since the trace's compute stage holds S3D-1's storage buffers already;
// the count is cleared each frame before the classification rather than
// reset here; the indirect dispatch runs in rows of WORLD_GROUP_ROW
// workgroups; and the denoiser's tile list, which FidelityFX SSSR fills
// with the tiles that hold a ray (ClassifyTiles' StoreDenoiserTile), holds
// every tile within a tile of one that does, since the denoise passes read
// their neighbours, and lists apart the tiles whose outputs hold an earlier
// frame's work, to be cleared (world_prepare_tiles).
// The screen-space method's result: a receiver whose lobe composition
// takes whole from the method, or an opaque one under a blended receiver
// (world_under_receiver), traces nothing.
@group(3) @binding(5) var world_screen_space:texture_2d<f32>;
@group(0) @binding(10) var classify_indirect:texture_storage_2d<rgba16float,write>;
@group(0) @binding(11) var classify_direction_pdf:texture_storage_2d<rgba16float,write>;
@group(0) @binding(12) var classify_length:texture_storage_2d<r32float,write>;
@group(0) @binding(13) var classify_rays:texture_storage_2d<r32uint,write>;
// The rays listed, cleared each frame before the classification (world.rs),
// and the trace's indirect arguments.
// The denoiser's tiles listed and the indirect dispatches over them: a
// workgroup a tile for the resolve and the temporal pass, four for the
// upsample.
struct WorldRayCount {
 rays:atomic<u32>,
 groups:array<u32,3>,
 tiles:atomic<u32>,
 tile_groups:array<u32,3>,
 upsample_groups:array<u32,3>,
}
@group(0) @binding(14) var<storage,read_write> world_ray_count:WorldRayCount;

// Whether tracing pixel `tracing` traces a ray this frame.
fn world_needs_ray(tracing:vec2<u32>)->bool {
 let pixel=world_traced_pixel(tracing);
 var confidence=0.;
 if all(vec2<u32>(pixel)<textureDimensions(world_screen_space)) {
  confidence=textureLoad(world_screen_space,pixel,0).a;
 }
 if world_fallback_share(pixel,confidence)<=0.001 {
  return false;
 }
 return !world_under_receiver(pixel,textureLoad(world_depth,pixel,0));
}
// Each tile's flag, 1 where a pixel of it needs a ray, which
// world_prepare_tiles reads.
@group(0) @binding(15) var<storage,read_write> world_tile_rays:array<u32>;
// Each tile's record of what its outputs hold: WORLD_TILE_HALF << h where
// the temporal pass's half h holds a frame's work, and
// WORLD_TILE_SINGLE where the resolve's and the upsample's targets do.
// Zero where they hold nothing, as on allocation.
@group(0) @binding(16) var<storage,read_write> world_tile_state:array<u32>;
const WORLD_TILE_HALF:u32=1u;
const WORLD_TILE_SINGLE:u32=4u;
// The denoiser's tile list (world_pack_tile), WORLD_TILE_NONE past its end
// to the end of its last row of workgroups.
@group(0) @binding(17) var<storage,read_write> world_denoise_tiles:array<u32>;
fn world_tile_index(tile:vec2<u32>)->u32 {
 return tile.y*world_tile_grid().x+tile.x;
}
var<workgroup> tile_rays:atomic<u32>;
var<workgroup> tile_base:u32;
@compute @workgroup_size(WORLD_TILE,WORLD_TILE)
fn world_classify(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let tracing=id.xy;
 var needs_ray=false;
 if all(tracing<vec2<u32>(world.reduced.xy)) {
  textureStore(classify_indirect,tracing,vec4(0.));
  textureStore(classify_direction_pdf,tracing,vec4(0.));
  textureStore(classify_length,tracing,vec4(0.));
  needs_ray=world_needs_ray(tracing);
 }
 var slot=0u;
 if needs_ray {
  slot=atomicAdd(&tile_rays,1u);
 }
 workgroupBarrier();
 if lane==0u {
  let rays=atomicLoad(&tile_rays);
  tile_base=atomicAdd(&world_ray_count.rays,rays);
  world_tile_rays[world_tile_index(group.xy)]=select(0u,1u,rays>0u);
 }
 let base=workgroupUniformLoad(&tile_base);
 if needs_ray {
  textureStore(classify_rays,world_ray_texel(base+slot),vec4(world_pack_ray(tracing),0u,0u,0u));
 }
}

// The denoiser's tile list, a thread a tile: a tile within a tile of one
// that holds a ray is denoised, its outputs recorded as holding this
// frame's work; another whose outputs still hold an earlier frame's (the
// temporal pass's half this frame writes, or the single targets) retires,
// its outputs cleared and recorded empty, so that a history read there
// finds no depth (the sky's 0, which disocclusion rejects), composition
// finds no world-space rays and no pass reads a stale neighbour. A tile
// that holds nothing is left out. The record is the outputs' own, not the
// stage's history's, so it holds whichever half a frame writes.
var<workgroup> tiles_listed:atomic<u32>;
var<workgroup> tiles_base:u32;
// A tile and its neighbours on each side.
const WORLD_TILE_REACH:i32=1;
@compute @workgroup_size(WORLD_TRACE_THREADS)
fn world_prepare_tiles(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let grid=world_tile_grid();
 var entry=WORLD_TILE_NONE;
 if id.x<grid.x*grid.y {
  let tile=vec2(id.x%grid.x,id.x/grid.x);
  var near_rays=false;
  for(var y=-WORLD_TILE_REACH;y<=WORLD_TILE_REACH;y++) {
   for(var x=-WORLD_TILE_REACH;x<=WORLD_TILE_REACH;x++) {
    let near=vec2<i32>(tile)+vec2(x,y);
    if all(near>=vec2(0)) && all(near<vec2<i32>(grid)) && world_tile_rays[world_tile_index(vec2<u32>(near))]!=0u {
     near_rays=true;
    }
   }
  }
  let written=(WORLD_TILE_HALF<<world.half)|WORLD_TILE_SINGLE;
  let state=world_tile_state[id.x];
  if near_rays {
   world_tile_state[id.x]=state|written;
   entry=world_pack_tile(tile,false);
  } else if (state&written)!=0u {
   world_tile_state[id.x]=state&~written;
   entry=world_pack_tile(tile,true);
  }
 }
 var slot=0u;
 if entry!=WORLD_TILE_NONE {
  slot=atomicAdd(&tiles_listed,1u);
 }
 workgroupBarrier();
 if lane==0u {
  tiles_base=atomicAdd(&world_ray_count.tiles,atomicLoad(&tiles_listed));
 }
 let base=workgroupUniformLoad(&tiles_base);
 if entry!=WORLD_TILE_NONE {
  world_denoise_tiles[base+slot]=entry;
 }
}

// `groups` workgroups in rows of WORLD_GROUP_ROW.
fn world_rows(groups:u32)->array<u32,3> {
 return array(min(groups,WORLD_GROUP_ROW),(groups+WORLD_GROUP_ROW-1u)/WORLD_GROUP_ROW,1u);
}
// The trace's indirect dispatch, a workgroup each WORLD_TRACE_THREADS
// listed rays, and the denoise passes', a workgroup a listed tile for the
// resolve and the temporal pass and four for the upsample, each in rows of
// WORLD_GROUP_ROW; the tile list's end marked to the end of its last row
// (world_denoise_entry), at most a row's entries (AR-12).
@compute @workgroup_size(1)
fn world_prepare_rays() {
 let rays=min(atomicLoad(&world_ray_count.rays),u32(world.reduced.x)*u32(world.reduced.y));
 world_ray_count.groups=world_rows((rays+WORLD_TRACE_THREADS-1u)/WORLD_TRACE_THREADS);
 let grid=world_tile_grid();
 let tiles=min(atomicLoad(&world_ray_count.tiles),grid.x*grid.y);
 world_ray_count.tile_groups=world_rows(tiles);
 world_ray_count.upsample_groups=world_rows(tiles*4u);
 let end=min(tiles+WORLD_GROUP_ROW,arrayLength(&world_denoise_tiles));
 for(var entry=tiles;entry<end;entry++) {
  world_denoise_tiles[entry]=WORLD_TILE_NONE;
 }
}
