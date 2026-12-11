// SGL's (PROVENANCE.md DFX-29, DFX-73): the passes that find the tiles SSR's
// denoiser works on, run between the intersection and spatial
// reconstruction, as AMD FidelityFX SSSR keeps ClassifyTiles in a pass of its
// own (sdk/include/FidelityFX/gpu/sssr/ffx_sssr_classify_tiles.h,
// https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, revision
// c6efa6bf7f2027b3ec94f28578bb5965eabb9e55). No AMD code is copied.

#include "ScreenSpaceReflectionStructures.fxh"
#include "SSR_Common.fxh"
#if SSR_DILATES_TILES
#define SSR_WRITES_TILE_LIST 1
#include "SSR_TileLists.fxh"
#endif

// The size of the reflections in tiles, and the half of the histories this
// frame writes.
struct DenoiserTilesConstants
{
    Tiles: vec2<i32>,
    History: u32,
    Padding0: u32,
}
@group(0) @binding(0) var<uniform> g_Constants: DenoiserTilesConstants;

#if SSR_DILATES_TILES
@group(0) @binding(1) var<uniform> g_SSRAttribs: ScreenSpaceReflectionAttribs;
@group(0) @binding(2) var<storage, read> g_TileHits: array<u32>;
@group(0) @binding(3) var<storage, read_write> g_TileList: TileListWriter;
@group(0) @binding(4) var<storage, read_write> g_TileDispatch: TileDispatch;
// Per tile, which textures an active frame wrote in it and no retired one
// has cleared since: the histories' halves in bits 0 and 1, the resolved
// targets and the output in bit 2.
@group(0) @binding(5) var<storage, read_write> g_TileHeld: array<u32>;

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
fn DilateDenoiserTilesCS(@builtin(global_invocation_id) Invocation: vec3<u32>)
{
    let Tile = vec2<i32>(Invocation.xy);
    if (any(Tile >= g_Constants.Tiles)) {
        return;
    }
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
        ListTile(Invocation.xy, 0u);
        g_TileHeld[Index] = Held | Written;
    } else if ((Held & Written) != 0u) {
        ListTile(Invocation.xy, SSR_TILE_RETIRED);
        g_TileHeld[Index] = Held & ~Written;
    }
}
#else
@group(0) @binding(1) var g_TextureIntersectSpecular: texture_2d<f32>;
@group(0) @binding(2) var g_LinearClamp: sampler;
@group(0) @binding(3) var<storage, read_write> g_TileHits: array<u32>;

// Whether any ray of a tile found a confident hit. One invocation per tile;
// each gather reads 2×2 rays.
@compute @workgroup_size(8, 8)
fn ClassifyDenoiserTilesCS(@builtin(global_invocation_id) Invocation: vec3<u32>)
{
#if SSR_OPTION_HALF_RESOLUTION
    const Rays = SSR_TILE_SIZE / 2;
#else
    const Rays = SSR_TILE_SIZE;
#endif
    let Tile = vec2<i32>(Invocation.xy);
    if (any(Tile >= g_Constants.Tiles)) {
        return;
    }
    let Size = vec2<f32>(textureDimensions(g_TextureIntersectSpecular));
    let Origin = vec2<f32>(Tile) * f32(Rays);
    var Confidence = vec4<f32>(0.0);
    for (var y = 1; y < Rays; y += 2)
    {
        for (var x = 1; x < Rays; x += 2)
        {
            let Corner = Origin + vec2<f32>(f32(x), f32(y));
            Confidence = max(Confidence, textureGather(3, g_TextureIntersectSpecular, g_LinearClamp, Corner / Size));
        }
    }
    g_TileHits[Tile.y * g_Constants.Tiles.x + Tile.x] = select(0u, 1u, any(Confidence > vec4<f32>(0.0)));
}
#endif
