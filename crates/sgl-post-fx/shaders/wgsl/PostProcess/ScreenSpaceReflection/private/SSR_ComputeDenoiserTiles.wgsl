// SGL's (PROVENANCE.md DFX-29, DFX-73): dilates the per-tile hit flags written
// by ComputeIntersectionCS and compacts active and retiring tiles into the
// denoiser's indirect tile list, as AMD FidelityFX SSSR lists tiles for its
// denoiser passes (sdk/include/FidelityFX/gpu/sssr/ffx_sssr_classify_tiles.h,
// https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, revision
// c6efa6bf7f2027b3ec94f28578bb5965eabb9e55). No AMD code is copied.

#include "ScreenSpaceReflectionStructures.fxh"
#include "SSR_Common.fxh"
#define SSR_WRITES_TILE_LIST 1
#include "SSR_TileLists.fxh"

// The size of the reflections in tiles, and the half of the histories this
// frame writes.
struct DenoiserTilesConstants
{
    Tiles: vec2<i32>,
    History: u32,
    Padding0: u32,
}
@group(0) @binding(0) var<uniform> g_Constants: DenoiserTilesConstants;
@group(0) @binding(1) var<uniform> g_SSRAttribs: ScreenSpaceReflectionAttribs;
@group(0) @binding(2) var<storage, read> g_TileHits: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_TileList: TileListWriter;
@group(0) @binding(4) var<storage, read_write> g_TileDispatch: TileDispatch;
// Per tile, which textures an active frame wrote in it and no retired one
// has cleared since: the histories' halves in bits 0 and 1, the resolved
// targets and the output in bit 2.
@group(0) @binding(5) var<storage, read_write> g_TileHeld: array<u32>;

// Workgroup-local compaction eliminates 64x global atomic contention on
// g_TileList.Count and g_TileDispatch.
var<workgroup> g_LocalTiles: array<u32, 64>;
var<workgroup> g_LocalCount: atomic<u32>;
var<workgroup> g_GlobalBase: u32;

// How far a confident hit reaches through the denoiser passes, in pixels
// along each axis, conservatively:
// - spatial reconstruction reads rays within SpatialReconstructionRadius
//   times a Poisson offset shorter than 1, rounded, a pixel. At half
//   resolution DFX-55 selects the containing 2x2 block, whose traced pixel
//   is at most one pixel beyond ceil(radius) in complete blocks. An odd
//   trailing row/column clamps to the preceding ray block, requiring the
//   existing two-pixel allowance;
// - temporal accumulation's 3×3 neighbourhood statistic, a pixel;
// - bilateral cleanup's kernel, i32(min(2 sigma, Radius)) pixels, its Radius
//   at most 2.
fn DenoiserReach() -> i32
{
#if SSR_OPTION_HALF_RESOLUTION
    let Rounding = 2;
#else
    let Rounding = 1;
#endif
    // DFX-30: each at most its kernel's largest, so the dilation's loops end whatever the attributes hold.
    let Spatial = clamp(i32(ceil(g_SSRAttribs.SpatialReconstructionRadius)), 0, SSR_SPATIAL_RECONSTRUCTION_MAX_RADIUS) + Rounding;
    let Bilateral = clamp(i32(2.0 * g_SSRAttribs.BilateralCleanupSpatialSigmaFactor), 0, SSR_BILATERAL_MAX_RADIUS);
    return Spatial + 1 + Bilateral;
}

// Lists each tile a hit lies within DenoiserReach of, and each that no hit
// reaches any more but whose textures of this frame still hold an earlier
// active frame's, which the passes then clear (SSR_TILE_RETIRED): the half
// of the histories this frame writes and the targets every frame writes.
// The other half retires in the frame after, which writes it. One
// invocation per tile. Tiles more than TileReach apart are at least
// 8 TileReach + 1 pixels apart, beyond the reach.
@compute @workgroup_size(8, 8)
fn DilateDenoiserTilesCS(@builtin(global_invocation_id) Invocation: vec3<u32>,
                         @builtin(local_invocation_index) LocalIndex: u32)
{
    if (LocalIndex == 0u) {
        atomicStore(&g_LocalCount, 0u);
    }
    workgroupBarrier();

    let Tile = vec2<i32>(Invocation.xy);
    if (all(Tile < g_Constants.Tiles)) {
        let TileReach = (DenoiserReach() + SSR_TILE_SIZE - 1) / SSR_TILE_SIZE;
        var Hits = 0u;
        for (var y = -TileReach; y <= TileReach; y++)
        {
            for (var x = -TileReach; x <= TileReach; x++)
            {
                let Neighbor = Tile + vec2<i32>(x, y);
                if (all(Neighbor >= vec2<i32>(0)) && all(Neighbor < g_Constants.Tiles)) {
                    Hits |= g_TileHits[Neighbor.y * g_Constants.Tiles.x + Neighbor.x];
                }
            }
        }
        let Index = Tile.y * g_Constants.Tiles.x + Tile.x;
        let Held = g_TileHeld[Index];
        let Written = (1u << g_Constants.History) | 4u;
        if (Hits != 0u) {
            let Slot = atomicAdd(&g_LocalCount, 1u);
            g_LocalTiles[Slot] = Invocation.x | (Invocation.y << 16u);
            g_TileHeld[Index] = Held | Written;
        } else if ((Held & Written) != 0u) {
            let Slot = atomicAdd(&g_LocalCount, 1u);
            g_LocalTiles[Slot] = Invocation.x | SSR_TILE_RETIRED | (Invocation.y << 16u);
            g_TileHeld[Index] = Held & ~Written;
        }
    }
    workgroupBarrier();

    let Count = atomicLoad(&g_LocalCount);
    if (LocalIndex == 0u && Count > 0u) {
        let Base = atomicAdd(&g_TileList.Count, Count);
        g_GlobalBase = Base;
        let Last = Base + Count - 1u;
        atomicMax(&g_TileDispatch.X, min(Last + 1u, SSR_TILES_PER_ROW));
        atomicMax(&g_TileDispatch.Y, Last / SSR_TILES_PER_ROW + 1u);
        atomicMax(&g_TileDispatch.Z, 1u);
    }
    workgroupBarrier();

    if (LocalIndex < Count) {
        g_TileList.Tiles[g_GlobalBase + LocalIndex] = g_LocalTiles[LocalIndex];
    }
}
