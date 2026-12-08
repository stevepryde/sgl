//! Rust mirror of clusters.wgsl: a view's cluster grid, and the words of a
//! cluster's header.

/// A view's cluster grid (`ClusterGrid` in clusters.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ClusterGrid {
    /// Clusters along x, y and z.
    pub dimensions: [u32; 3],
    /// How a point finds its cluster: `CLUSTER_PERSPECTIVE`,
    /// `CLUSTER_ORTHOGRAPHIC` or `CLUSTER_WORLD`.
    pub kind: u32,
    /// A view's: clusters per pixel along x and y, then the z slicing's
    /// factors. A world grid's: its cells' origin, then one over their side.
    pub factors: [f32; 4],
}

impl ClusterGrid {
    /// One cluster: culled lists, whatever the point.
    pub const LIST: Self = Self {
        dimensions: [1; 3],
        kind: CLUSTER_PERSPECTIVE,
        factors: [0.; 4],
    };
}

/// A perspective view's grid (`CLUSTER_PERSPECTIVE`).
pub(crate) const CLUSTER_PERSPECTIVE: u32 = 0;
/// An orthographic view's grid (`CLUSTER_ORTHOGRAPHIC`).
pub(crate) const CLUSTER_ORTHOGRAPHIC: u32 = 1;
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
/// limit there.
/// Past it a cluster keeps its live lights, then its baked lights, then its
/// decals, in the scene's order.
pub(crate) const CLUSTER_MOST_ITEMS: usize = 8192;

#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 5] {
    use crate::shading::layout_tests::Constant;
    [
        ("CLUSTER_HEADER_WORDS", CLUSTER_HEADER_WORDS as u32),
        ("CLUSTER_MOST_ITEMS", CLUSTER_MOST_ITEMS as u32),
        ("CLUSTER_PERSPECTIVE", CLUSTER_PERSPECTIVE),
        ("CLUSTER_ORTHOGRAPHIC", CLUSTER_ORTHOGRAPHIC),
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
