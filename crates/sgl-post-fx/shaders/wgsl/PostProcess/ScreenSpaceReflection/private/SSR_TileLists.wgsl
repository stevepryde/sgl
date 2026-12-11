// SGL's (PROVENANCE.md DFX-29, DFX-73): the lists of 8x8 tiles the passes
// dispatch over, as AMD FidelityFX SSSR's ClassifyTiles lists tiles for its
// intersection and denoiser passes
// (sdk/include/FidelityFX/gpu/sssr/ffx_sssr_classify_tiles.h,
// https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, revision
// c6efa6bf7f2027b3ec94f28578bb5965eabb9e55). No AMD code is copied.
// SSR_TILE_SIZE, the side of a tile in pixels, is a shader macro whose owner
// is the host's TILE_SIZE (screen_space_reflection.rs).

#ifndef _SSR_TILE_LISTS_FXH_
#define _SSR_TILE_LISTS_FXH_

// A list is dispatched a workgroup a tile in rows of this many, so no
// dimension of the dispatch nears WebGPU's 65535 workgroups at any size.
#define SSR_TILES_PER_ROW 64
// A listed tile is its column in bits 0-14, its row in bits 16-31, and
// whether it is retired: in no pass's reach any more, but still holding what
// an earlier frame wrote there, which the passes replace with what an
// inactive tile holds.
#define SSR_TILE_RETIRED 32768u

struct TileDispatch
{
    X: atomic<u32>,
    Y: atomic<u32>,
    Z: atomic<u32>,
}

#ifdef SSR_WRITES_TILE_LIST
struct TileListWriter
{
    Count: atomic<u32>,
    Tiles: array<u32>,
}

// Lists a tile in the includer's g_TileList and dispatches it in
// g_TileDispatch, both cleared at the start of the frame's passes.
fn ListTile(Tile: vec2<u32>, Flags: u32)
{
    let Index = atomicAdd(&g_TileList.Count, 1u);
    g_TileList.Tiles[Index] = Tile.x | Flags | (Tile.y << 16u);
    atomicMax(&g_TileDispatch.X, min(Index + 1u, SSR_TILES_PER_ROW));
    atomicMax(&g_TileDispatch.Y, Index / SSR_TILES_PER_ROW + 1u);
    atomicMax(&g_TileDispatch.Z, 1u);
}
#else
struct TileList
{
    Count: u32,
    Tiles: array<u32>,
}

struct ListedTile
{
    // Its first pixel.
    Origin: vec2<i32>,
    // Whether the pass works on it.
    Active: bool,
    Retired: bool,
}

// The tile of the includer's g_TileList a workgroup works on: neither
// active nor retired past the end of the list's last row.
fn LoadListedTile(WorkGroup: vec3<u32>) -> ListedTile
{
    let Index = WorkGroup.y * SSR_TILES_PER_ROW + WorkGroup.x;
    if (Index >= g_TileList.Count) {
        return ListedTile(vec2<i32>(0), false, false);
    }
    let Packed = g_TileList.Tiles[Index];
    let Retired = (Packed & SSR_TILE_RETIRED) != 0u;
    return ListedTile(vec2<i32>(vec2<u32>(Packed & 0x7FFFu, Packed >> 16u)) * SSR_TILE_SIZE, !Retired, Retired);
}
#endif

#endif // _SSR_TILE_LISTS_FXH_
