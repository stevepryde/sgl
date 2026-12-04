//! Bounding volume hierarchies flattened depth first with escape links, so
//! a walk in their own order needs no traversal stack. Each primitive occurs
//! in exactly one leaf, whose records follow its node. A node's escape is an
//! absolute address in the source: a model's BVH is built from zero when it
//! is prepared and rebased where it is placed (`rebase`). An interior node
//! records the axis it split along, its first child the side lower along
//! it, so a ray travelling down that axis takes its second child first
//! (`SCENE_BVH_AXIS_SHIFT`, `scene_rays_walk.wgsl`). One builder and node
//! record serve both levels of the source: a model's BVH, whose leaf records
//! name its triangles, and the instance BVHs (`instances`), whose leaf
//! records name instance entries.
//!
//! Each level splits as Wicked Engine builds its acceleration structures
//! (`Split`; 4323a33c `wiScene.cpp` 487, its TLAS `FLAG_PREFER_FAST_BUILD`,
//! and `wiScene_Components.cpp` 1392, a static BLAS
//! `FLAG_PREFER_FAST_TRACE`): a model's BVH, built once where it is
//! prepared, for fast traversal by the binned surface area heuristic (Wald
//! 2007, "On fast construction of SAH-based bounding volume hierarchies");
//! the instance BVHs, rebuilt on the render thread every traced frame or
//! after a static edit, for fast building by PBRT 4e's EqualCounts median
//! split.
use super::RayMesh;
use glam::Vec3;

/// A node's record in the source: eight words, a third fewer than the
/// twelve it took while it also stored where a leaf's records start, which
/// is the word after the leaf, and padding (sgl#965). An interior node's
/// first child follows it, and a leaf's primitive records follow the leaf.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Node {
    min: [f32; 3],
    /// The word after this node's subtree: its next sibling or an ancestor's.
    escape: u32,
    max: [f32; 3],
    /// A leaf's primitives in its low bits (`COUNT_MASK`), one to
    /// `LEAF_PRIMITIVES`; zero there for an interior node, whose split axis
    /// (0 to 2) lies above them (`AXIS_SHIFT`).
    shape: u32,
}

/// A node record's words.
const NODE_WORDS: usize = std::mem::size_of::<Node>() / 4;
/// The bits of `Node::shape` that count a leaf's primitives
/// (`SCENE_BVH_COUNT_MASK`).
pub(super) const COUNT_MASK: u32 = 0xff;
/// The bit of `Node::shape` an interior node's split axis starts at
/// (`SCENE_BVH_AXIS_SHIFT`).
pub(super) const AXIS_SHIFT: u32 = 8;
/// The most primitives a leaf holds, which a walk on the GPU trusts no leaf
/// beyond (`SCENE_BVH_LEAF_PRIMITIVES`).
pub(super) const LEAF_PRIMITIVES: usize = 4;

/// How a BVH splits its nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Split {
    /// The binned surface area heuristic: a node of more than
    /// `LEAF_PRIMITIVES` splits at the cheapest of the boundaries of
    /// `SAH_BINS` equal bins of its primitives' centroid bounds along each
    /// axis, each side costed by its area times its primitives, as the
    /// binned builder Godot ships through Embree evaluates all three axes
    /// (b130438 `thirdparty/embree/kernels/builders/heuristic_binning.h`,
    /// Apache-2.0; practice); a node of four or fewer is a leaf, as
    /// Embree's Triangle4 builder never splits one (`bvh/bvh_builder_sah.cpp`
    /// 453, its least leaf of four). Changed from Embree, measured on
    /// Hyperdrive's route (sgl#187): it costs each primitive where Embree
    /// costs blocks of four, and bins 16 where Embree bins 32
    /// (`builders/bvh_builder_sah.h` 10); together they cost 5% more of its
    /// dynamic GI rays' GPU time, and 32 bins alone a third more build time
    /// for 2% fewer visits. PBRT 4e's leaf rule, which splits four or fewer
    /// where that costs less, traced as fast but took a quarter more memory
    /// and a fifth more visits in a forest's worst ray. Primitives whose
    /// centroids coincide, and nodes at `MOST_SAH_DEPTH` and deeper, split
    /// at their median. It replaced EqualCounts for models, whose halves
    /// overlap on long, thin triangles: a dynamic GI probe ray over
    /// Hyperdrive's route visited 204 nodes and tested 34 triangles on the
    /// CPU, 101 and 10 with this build.
    SurfaceArea,
    /// PBRT 4e's EqualCounts: the longest axis of the node's bounds, at the
    /// median by centroid (`median`). A tree's size depends only on its
    /// primitive count (`words`).
    EqualCounts,
}

/// The bins along each axis of a node's centroid bounds: Wald 2007's 16.
const SAH_BINS: usize = 16;
/// The depth from which a surface area split takes the median instead, so
/// a tree's depth stays bounded however its primitives lie: twice Embree's
/// `maxDepth`, past which Embree makes leaves. Hyperdrive's 134,000-triangle
/// world reaches 25.
const MOST_SAH_DEPTH: usize = 64;

/// Where a node of `count` primitives splits at their median, or None for
/// a leaf: EqualCounts, and a surface area split that no boundary serves.
fn median(count: usize) -> Option<usize> {
    (count > LEAF_PRIMITIVES).then_some(count / 2)
}

/// The words an EqualCounts BVH over `primitives` leaf records of `T`
/// takes. It grows with their count: one more primitive splits no fewer
/// nodes.
pub(super) fn words<T>(primitives: usize) -> usize {
    fn nodes(primitives: usize) -> usize {
        match median(primitives) {
            Some(middle) => 1 + nodes(middle) + nodes(primitives - middle),
            None => 1,
        }
    }
    if primitives == 0 {
        return 0;
    }
    nodes(primitives) * NODE_WORDS + primitives * std::mem::size_of::<T>() / 4
}

/// Half the surface area of a box, which the SAH compares.
fn half_area(min: Vec3, max: Vec3) -> f32 {
    let extent = (max - min).max(Vec3::ZERO);
    extent.x * extent.y + extent.y * extent.z + extent.z * extent.x
}

/// The bounds of a node's primitives and of their centroids, which a split
/// finds for each child as it partitions them, as Embree's PrimInfo carries
/// them, so no level passes over its primitives to bound them again.
#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
    centroid_min: Vec3,
    centroid_max: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
        centroid_min: Vec3::INFINITY,
        centroid_max: Vec3::NEG_INFINITY,
    };

    fn add<T>(&mut self, p: &Primitive<T>) {
        self.min = self.min.min(p.min);
        self.max = self.max.max(p.max);
        self.centroid_min = self.centroid_min.min(p.centroid);
        self.centroid_max = self.centroid_max.max(p.centroid);
    }

    fn of<T>(primitives: &[Primitive<T>]) -> Self {
        let mut bounds = Self::EMPTY;
        for p in primitives {
            bounds.add(p);
        }
        bounds
    }
}

/// A node's split: how many of its reordered primitives go left, the bounds
/// of each side, and the axis it split along, the left side's centroids no
/// higher along it than the right's.
type Halves = (usize, Bounds, Bounds, usize);

/// Splits `primitives`, bounded by `bounds`, at their median by centroid
/// along its longest axis (EqualCounts), or None for a leaf.
fn split_median<T>(primitives: &mut [Primitive<T>], bounds: &Bounds) -> Option<Halves> {
    let middle = median(primitives.len())?;
    let axis = (bounds.max - bounds.min).max_position();
    primitives.select_nth_unstable_by(middle, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
    let (left, right) = primitives.split_at(middle);
    Some((middle, Bounds::of(left), Bounds::of(right), axis))
}

/// Where a node of `primitives`, bounded by `bounds`, splits them by the
/// surface area heuristic, ordered so the first that many go left; None for
/// a leaf.
fn split_surface_area<T>(primitives: &mut [Primitive<T>], bounds: &Bounds) -> Option<Halves> {
    let count = primitives.len();
    if count <= LEAF_PRIMITIVES {
        return None;
    }
    let low = bounds.centroid_min;
    let extent = bounds.centroid_max - low;
    // Each axis's bins per unit, as Embree's BinMapping scales once a node;
    // none along an axis the centroids do not span.
    let scale = Vec3::select(
        extent.cmpgt(Vec3::ZERO),
        SAH_BINS as f32 / extent,
        Vec3::ZERO,
    );
    // Each centroid's bin along `axis`, the first at `low`, the last at
    // the centroids' greatest.
    let bin = |p: &Primitive<T>, axis: usize| {
        (((p.centroid[axis] - low[axis]) * scale[axis]) as usize).min(SAH_BINS - 1)
    };
    let empty = (0, Vec3::INFINITY, Vec3::NEG_INFINITY);
    // Every axis's bins in one pass over the primitives.
    let mut bins = [[empty; SAH_BINS]; 3];
    for p in primitives.iter() {
        for (axis, bins) in bins.iter_mut().enumerate() {
            if scale[axis] > 0. {
                let b = &mut bins[bin(p, axis)];
                *b = (b.0 + 1, b.1.min(p.min), b.2.max(p.max));
            }
        }
    }
    // The cheapest boundary: (cost, axis, the first bin to the right).
    let mut best: Option<(f32, usize, usize)> = None;
    for axis in (0..3).filter(|&axis| scale[axis] > 0.) {
        let bins = &bins[axis];
        // Each boundary's left count and area, then its right ones.
        let mut left = [(0, 0.); SAH_BINS];
        let mut sweep = empty;
        for (at, b) in bins.iter().enumerate().take(SAH_BINS - 1) {
            sweep = (sweep.0 + b.0, sweep.1.min(b.1), sweep.2.max(b.2));
            left[at + 1] = (sweep.0, half_area(sweep.1, sweep.2));
        }
        let mut sweep = empty;
        for at in (1..SAH_BINS).rev() {
            let b = bins[at];
            sweep = (sweep.0 + b.0, sweep.1.min(b.1), sweep.2.max(b.2));
            let (left_count, left_area) = left[at];
            if left_count == 0 || sweep.0 == 0 {
                continue;
            }
            let cost = left_area * left_count as f32 + half_area(sweep.1, sweep.2) * sweep.0 as f32;
            if best.is_none_or(|(least, ..)| cost < least) {
                best = Some((cost, axis, at));
            }
        }
    }
    // Coincident centroids: no boundary separates them.
    let Some((_, axis, first_right)) = best else {
        return split_median(primitives, bounds);
    };
    // Partition by the same bins the costs counted, bounding each side.
    let (mut left, mut right) = (Bounds::EMPTY, Bounds::EMPTY);
    let mut middle = 0;
    for at in 0..count {
        let p = &primitives[at];
        if bin(p, axis) < first_right {
            left.add(p);
            primitives.swap(middle, at);
            middle += 1;
        } else {
            right.add(p);
        }
    }
    Some((middle, left, right, axis))
}

/// Adds `by` to every word of the BVH `words` holds, as `append` laid it
/// out from its first word, that addresses the source: each node's escape.
/// Nodes follow each other depth first, a leaf's primitive records after
/// it, so one pass over the words visits every node once.
pub(super) fn rebase(words: &mut [u32], by: u32) {
    let leaf_words = std::mem::size_of::<LeafPrimitive>() / 4;
    let mut at = 0;
    while at < words.len() {
        let node: &mut Node =
            bytemuck::from_bytes_mut(bytemuck::cast_slice_mut(&mut words[at..at + NODE_WORDS]));
        node.escape += by;
        at += NODE_WORDS + (node.shape & COUNT_MASK) as usize * leaf_words;
    }
}

/// A leaf primitive's record in the source: a triangle of one of the model's
/// meshes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LeafPrimitive {
    mesh: u32,
    triangle: u32,
}

/// A primitive a BVH bounds, its centroid, which the splits order it by,
/// and its leaf record.
pub(crate) struct Primitive<T> {
    min: Vec3,
    max: Vec3,
    centroid: Vec3,
    leaf: T,
}

impl<T> Primitive<T> {
    /// A primitive within `min` and `max`, finite, named by `leaf`.
    pub fn new(min: Vec3, max: Vec3, leaf: T) -> Self {
        Self {
            min,
            max,
            centroid: min * 0.5 + max * 0.5,
            leaf,
        }
    }
}

/// Appends the BVH of `meshes`' triangles to `words` by the surface area
/// heuristic, whose first word is stored at source word `base`, and returns
/// its root's address, zero when there are no triangles. The scene
/// validated the geometry: indices name vertices and positions are finite.
pub(super) fn append(meshes: &[RayMesh<'_>], words: &mut Vec<u32>, base: u32) -> u32 {
    let mut primitives = Vec::new();
    for (mesh_id, mesh) in meshes.iter().enumerate() {
        for (triangle, indices) in mesh.indices.chunks_exact(3).enumerate() {
            let p =
                [0, 1, 2].map(|i| Vec3::from_array(mesh.vertices[indices[i] as usize].position));
            primitives.push(Primitive::new(
                p[0].min(p[1]).min(p[2]),
                p[0].max(p[1]).max(p[2]),
                LeafPrimitive {
                    mesh: mesh_id as u32,
                    triangle: triangle as u32,
                },
            ));
        }
    }
    append_primitives(&mut primitives, Split::SurfaceArea, words, base)
}

/// Appends the BVH of `primitives`, split as `split` says, to `words`,
/// whose first word is stored at source word `base`, and returns its root's
/// address, zero when there are none. Their bounds are finite.
pub(super) fn append_primitives<T: bytemuck::Pod>(
    primitives: &mut [Primitive<T>],
    split: Split,
    words: &mut Vec<u32>,
    base: u32,
) -> u32 {
    if primitives.is_empty() {
        return 0;
    }
    let root = base + words.len() as u32;
    build(primitives, &Bounds::of(primitives), split, 0, words, base);
    root
}

/// Builds the subtree over `primitives`, bounded by `bounds`, `depth`
/// below the root.
fn build<T: bytemuck::Pod>(
    primitives: &mut [Primitive<T>],
    bounds: &Bounds,
    split: Split,
    depth: usize,
    words: &mut Vec<u32>,
    base: u32,
) {
    let at = words.len();
    words.resize(at + NODE_WORDS, 0);
    let halves = match split {
        Split::SurfaceArea if depth < MOST_SAH_DEPTH => split_surface_area(primitives, bounds),
        _ => split_median(primitives, bounds),
    };
    let shape = if let Some((middle, left_bounds, right_bounds, axis)) = halves {
        let (left, right) = primitives.split_at_mut(middle);
        build(left, &left_bounds, split, depth + 1, words, base);
        build(right, &right_bounds, split, depth + 1, words, base);
        (axis as u32) << AXIS_SHIFT
    } else {
        for p in primitives.iter() {
            words.extend_from_slice(bytemuck::cast_slice(&[p.leaf]));
        }
        primitives.len() as u32
    };
    let node = Node {
        // Outward rounded bounds compensate representational rounding only;
        // they never enlarge the actual triangle or the caller's query interval.
        min: bounds.min.to_array().map(|v| v.next_down().max(f32::MIN)),
        max: bounds.max.to_array().map(|v| v.next_up().min(f32::MAX)),
        // Exclusive subtree end is also the next sibling/ancestor sibling. A
        // root's escape is the traversal bound, so a walk is right at any
        // depth, whatever its stack holds.
        escape: base + words.len() as u32,
        shape,
    };
    words[at..at + NODE_WORDS].copy_from_slice(bytemuck::cast_slice(&[node]));
}

/// The WGSL twins of the node and leaf primitive records, in bytes.
#[cfg(test)]
pub(super) fn layout() -> [(&'static str, usize); 8] {
    use std::mem::{offset_of, size_of};
    [
        ("SCENE_BVH_NODE_WORDS", size_of::<Node>()),
        ("SCENE_BVH_NODE_MIN", offset_of!(Node, min)),
        ("SCENE_BVH_NODE_ESCAPE", offset_of!(Node, escape)),
        ("SCENE_BVH_NODE_MAX", offset_of!(Node, max)),
        ("SCENE_BVH_NODE_SHAPE", offset_of!(Node, shape)),
        ("SCENE_BVH_PRIMITIVE_WORDS", size_of::<LeafPrimitive>()),
        ("SCENE_BVH_PRIMITIVE_MESH", offset_of!(LeafPrimitive, mesh)),
        (
            "SCENE_BVH_PRIMITIVE_TRIANGLE",
            offset_of!(LeafPrimitive, triangle),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::{
        AXIS_SHIFT, COUNT_MASK, LEAF_PRIMITIVES, NODE_WORDS, Node, Primitive, RayMesh, Split,
        append, append_primitives, rebase,
    };
    use crate::asset::Vertex;
    use crate::scene::mesh_ranges::MeshRanges;
    use glam::Vec3;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Checks the subtree at word `at` of `words` lies within `bounds`,
    /// counts each leaf record of `primitives` it names in `seen`, and
    /// checks each interior node's first child holds the primitives lower
    /// along the axis it records; returns the word after it and the least
    /// and greatest of its primitives' centres.
    fn check_subtree(
        words: &[u32],
        at: usize,
        bounds: [Vec3; 2],
        primitives: &[[Vec3; 2]],
        seen: &mut [u32],
    ) -> (usize, [Vec3; 2]) {
        let node: Node = *bytemuck::from_bytes(bytemuck::cast_slice(&words[at..at + NODE_WORDS]));
        let [min, max] = [Vec3::from(node.min), Vec3::from(node.max)];
        assert!(
            min.cmpge(bounds[0]).all() && max.cmple(bounds[1]).all(),
            "node at {at} lies within its parent"
        );
        let escape = node.escape as usize;
        assert!(escape > at, "node at {at} escapes forward");
        let count = (node.shape & COUNT_MASK) as usize;
        if count == 0 {
            let (right, first) =
                check_subtree(words, at + NODE_WORDS, [min, max], primitives, seen);
            let (end, second) = check_subtree(words, right, [min, max], primitives, seen);
            assert_eq!(end, escape, "node at {at} escapes past its children");
            let axis = (node.shape >> AXIS_SHIFT) as usize;
            assert!(axis < 3, "node at {at} splits along axis {axis}");
            assert!(
                first[1][axis] <= second[0][axis],
                "node at {at}: its first child reaches {} along axis {axis}, past its second's {}",
                first[1][axis],
                second[0][axis]
            );
            return (escape, [first[0].min(second[0]), first[1].max(second[1])]);
        }
        assert!(count <= LEAF_PRIMITIVES, "leaf at {at} holds {count}");
        assert_eq!(node.shape as usize, count, "leaf at {at} records no axis");
        let mut centres = [Vec3::INFINITY, Vec3::NEG_INFINITY];
        for &index in &words[at + NODE_WORDS..at + NODE_WORDS + count] {
            let [p_min, p_max] = primitives[index as usize];
            assert!(
                p_min.cmpge(min).all() && p_max.cmple(max).all(),
                "leaf at {at} bounds primitive {index}"
            );
            let centre = p_min * 0.5 + p_max * 0.5;
            centres = [centres[0].min(centre), centres[1].max(centre)];
            seen[index as usize] += 1;
        }
        assert_eq!(
            escape,
            at + NODE_WORDS + count,
            "leaf at {at} escapes past its records"
        );
        (escape, centres)
    }

    // Plausible defects: a split's partition that drops or repeats a
    // primitive, or puts none on one side; a leaf of more than
    // LEAF_PRIMITIVES, which the GPU walk does not trust, as a surface area
    // split that keeps coincident centroids together would make; a node
    // whose bounds miss what lies beneath it, which hides it from a ray; an
    // escape that does not lead past its subtree; an interior node that
    // records another axis than it split along, or whose children are
    // swapped, so a ray travelling down that axis would take the farther
    // child first and prune nothing; and an EqualCounts BVH larger than
    // `words` says, which would write an instance BVH past its range. The
    // oracle is the input: each primitive's own bounds, named once, and
    // their centres, the first child's no higher along the node's axis than
    // the second's. Long, thin primitives as a road's, small ones, and a
    // cluster of coincident centroids no bin separates. CPU only: nothing
    // reaches a GPU walk.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_bvh_names_each_primitive_once_within_its_bounds() {
        let mut seed = 0x2468_ace1_u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        for (split, count) in [Split::SurfaceArea, Split::EqualCounts]
            .into_iter()
            .flat_map(|split| {
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 64, 1000, 5000].map(|count| (split, count))
            })
        {
            let bounds: Vec<[Vec3; 2]> = (0..count)
                .map(|index| {
                    let at = Vec3::new(random(), random(), random()) * 200. - 100.;
                    let size = match index % 4 {
                        // Along x, as a road's strip.
                        0 => Vec3::new(60. * random(), 0.01, 0.4),
                        1 => Vec3::new(0.2, 8. * random(), 30. * random()),
                        2 => Vec3::splat(0.05),
                        // Coincident centroids.
                        _ => {
                            let half = random();
                            return [Vec3::splat(3. - half), Vec3::splat(3. + half)];
                        }
                    };
                    [at, at + size]
                })
                .collect();
            let mut primitives: Vec<Primitive<u32>> = bounds
                .iter()
                .enumerate()
                .map(|(index, &[min, max])| Primitive::new(min, max, index as u32))
                .collect();
            let mut words = Vec::new();
            let root = append_primitives(&mut primitives, split, &mut words, 0);
            assert_eq!(root, 0);
            if split == Split::EqualCounts {
                assert_eq!(words.len(), super::words::<u32>(count), "{count}");
            }
            let mut seen = vec![0; count];
            let everything = [Vec3::splat(f32::MIN), Vec3::splat(f32::MAX)];
            let (end, _) = check_subtree(&words, 0, everything, &bounds, &mut seen);
            assert_eq!(
                end,
                words.len(),
                "{split:?} {count}: the root's subtree is the BVH"
            );
            assert!(seen.iter().all(|&n| n == 1), "{split:?} {count}: {seen:?}");
        }
    }

    // Plausible defects: a rebase that misses a node's escape, adds to a
    // node's count and axis word, or steps over a leaf's records by the
    // wrong stride and so rebases primitive records as nodes. The oracle is the builder itself, given
    // the final base where the scene used to build models: the words built
    // from zero and rebased must be the words built at the base. CPU only:
    // no rebased words reach a GPU traversal here.
    #[wasm_bindgen_test(unsupported = test)]
    fn rebased_words_match_words_built_in_place() {
        let mut seed = 0x1357_9bdf_u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let meshes: Vec<(Vec<Vertex>, Vec<u32>)> = [1usize, 3, 7, 61, 200]
            .into_iter()
            .map(|triangles| {
                let vertices = (0..triangles * 3)
                    .map(|_| Vertex {
                        position: [random() * 16., random() * 16., random() * 16.],
                        ..bytemuck::Zeroable::zeroed()
                    })
                    .collect();
                (vertices, (0..triangles as u32 * 3).collect())
            })
            .collect();
        let ranges: Vec<_> = meshes
            .iter()
            .map(|(vertices, indices)| MeshRanges::new(vertices, indices))
            .collect();
        let rays: Vec<_> = meshes
            .iter()
            .zip(&ranges)
            .map(|((vertices, indices), ranges)| RayMesh {
                vertices,
                indices,
                ranges,
                shader_data: &[],
            })
            .collect();
        for base in [1, 4096, 0x00ab_cdef] {
            let mut in_place = Vec::new();
            let root = append(&rays, &mut in_place, base);
            let mut rebased = Vec::new();
            let from_zero = append(&rays, &mut rebased, 0);
            rebase(&mut rebased, base);
            assert_eq!(from_zero + base, root);
            assert_eq!(rebased, in_place, "base {base}");
        }
    }
}
