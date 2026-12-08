//! Rust mirror of clusters.wgsl: a view's cluster grid, and the words of a
//! cluster's header and of a camera's tile.

/// A view's cluster grid (`ClusterGrid` in clusters.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ClusterGrid {
    /// A camera's tiles along x and y, or a world grid's cells along x, y
    /// and z; 1 along an axis the clusters do not split.
    pub dimensions: [u32; 3],
    /// How a point finds its cluster: `CLUSTER_LIST`, `CLUSTER_TILES` or
    /// `CLUSTER_WORLD`.
    pub kind: u32,
    /// A world grid's cells' origin, then one over their side; zero
    /// otherwise.
    pub factors: [f32; 4],
}

impl ClusterGrid {
    /// One cluster: culled lists, whatever the point.
    pub const LIST: Self = Self {
        dimensions: [1; 3],
        kind: CLUSTER_LIST,
        factors: [0.; 4],
    };

    /// A camera's `tiles` along x and y (`CLUSTER_TILES`).
    pub fn tiles(tiles: [u32; 2]) -> Self {
        Self {
            dimensions: [tiles[0], tiles[1], 1],
            kind: CLUSTER_TILES,
            factors: [0.; 4],
        }
    }
}

/// One cluster, whatever the point (`CLUSTER_LIST`).
pub(crate) const CLUSTER_LIST: u32 = 0;
/// A camera's tiles, which the light culling stage fills
/// (`CLUSTER_TILES`).
pub(crate) const CLUSTER_TILES: u32 = 1;
/// A world-space grid of cubic cells, and one cluster after them for a
/// point outside (`CLUSTER_WORLD`).
pub(crate) const CLUSTER_WORLD: u32 = 2;

/// A cluster's header in `Clusters::data`: its first item, then its live
/// lights', baked lights' and decals' counts.
pub(crate) const CLUSTER_HEADER_WORDS: usize = 4;
/// The most lights and decals one cluster lists (`CLUSTER_MOST_ITEMS`,
/// AR-12): the top of Godot's `rendering/limits/cluster_builder/
/// max_clustered_elements` range, the most elements its cluster builder
/// holds a view (servers/rendering/rendering_server.cpp, revision
/// ed1daf0bf001b61586d9930840f2f1394092c079; its default is 512). A single
/// cluster lists a probe capture's every light and decal in the scene and a
/// ray hit's every one reaching the view, and a dynamic GI probe ray's hit
/// outside the cascades' box every one reaching it, so this is a scene's
/// limit there; a camera's candidates, every light and decal its frustum
/// may hold, number no more, and so neither does a tile's list.
/// Past it a cluster keeps its live lights, then its baked lights, then its
/// decals, in the scene's order.
pub(crate) const CLUSTER_MOST_ITEMS: usize = 8192;
/// A camera's tiles' side in pixels (`CLUSTER_TILE_SIZE`): Wicked Engine
/// 4323a33's (`TILED_CULLING_BLOCKSIZE`), one light culling workgroup a
/// tile. Measured against 16 (D-183), the opaque lighting took no less
/// time and the culling three times as long.
pub(crate) const CLUSTER_TILE_SIZE: u32 = 32;
/// The words of a camera's tile (`CLUSTER_TILE_WORDS`): its depth-masked
/// list's header, its frustum list's header, where its slices begin, the
/// slices per metre, its occupied slices, and one spare.
pub(crate) const CLUSTER_TILE_WORDS: usize = 12;

#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 7] {
    use crate::shading::layout_tests::Constant;
    [
        ("CLUSTER_HEADER_WORDS", CLUSTER_HEADER_WORDS as u32),
        ("CLUSTER_MOST_ITEMS", CLUSTER_MOST_ITEMS as u32),
        ("CLUSTER_TILE_SIZE", CLUSTER_TILE_SIZE),
        ("CLUSTER_TILE_WORDS", CLUSTER_TILE_WORDS as u32),
        ("CLUSTER_LIST", CLUSTER_LIST),
        ("CLUSTER_TILES", CLUSTER_TILES),
        ("CLUSTER_WORLD", CLUSTER_WORLD),
    ]
    .map(|(name, value)| Constant::new("geometry", name, naga::Literal::U32(value)))
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 1] {
    use crate::shading::layout_tests::mirror;
    [mirror!(
        "geometry",
        "ClusterGrid",
        ClusterGrid,
        [dimensions, kind, factors]
    )]
}
