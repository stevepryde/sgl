//! Quantized 4-wide bounding volume hierarchies (QBVH4, Ylitie et al. 2017)
//! with 64-byte interior nodes storing 8-bit quantized child bounds relative
//! to a shared `f32` origin and power-of-2 axis scales, plus 4 child
//! references and an `escape` link. Interior nodes are laid out depth-first
//! before leaves so every interior node fits in one GPU cache line, 4 child
//! boxes are unpacked with `unpack4x8unorm` and slab-tested simultaneously in
//! `vec4<f32>`, and tree depth and interior-node memory drop dramatically vs
//! BVH2. Each interior node's `escape` points immediately after its interior
//! subtree so a GPU walk whose fixed stack fills on an arbitrarily deep tree
//! falls back to an exact escape walk without losing a hit. Each primitive
//! occurs in exactly one leaf, whose first word is its primitive count
//! followed by its records. Addresses in the ray instance buffer are absolute: a model's
//! BVH is built from zero when prepared and rebased where it is placed
//! (`rebase`). One builder and node record serve both levels: a
//! model's BVH, whose leaf records name its triangles, and the instance BVHs
//! (`instances`), whose leaf records name instance entries.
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
use std::ops::Range;

/// A 4-wide quantized interior BVH node (QBVH4): 16 words (64 bytes, one GPU
/// cache line).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Node {
    /// Quantization origin (exact `f32` minimum corner across active children).
    base_min: [f32; 3],
    /// Packed IEEE-754 biased exponents (`u8` per axis: x in bits 0..7, y in
    /// 8..15, z in 16..23), decoding to power-of-2 scales `f32::from_bits(e << 23)`.
    exponents: u32,
    /// Quantized child min bounds (4 children packed as 4 x `u8` per axis).
    qmin: [u32; 3],
    /// Word immediately after this interior node's interior subtree.
    escape: u32,
    /// Quantized child max bounds (4 children packed as 4 x `u8` per axis).
    qmax: [u32; 3],
    padding: u32,
    /// 4 child references: `0` for an unused slot, bit 31 (`LEAF_BIT`) for a
    /// leaf whose first word is its primitive count, else an interior node's
    /// word address.
    children: [u32; 4],
}

/// An interior node record's words (16 words = 64 bytes).
pub(super) const NODE_WORDS: usize = std::mem::size_of::<Node>() / 4;
/// Bit 31 of a child reference or root, marking a leaf whose first word is its
/// primitive count (`SCENE_BVH_LEAF_BIT`).
pub(super) const LEAF_BIT: u32 = 0x8000_0000;
/// The most primitives a leaf holds, which a walk on the GPU trusts no leaf
/// beyond (`SCENE_BVH_LEAF_PRIMITIVES`).
pub(super) const LEAF_PRIMITIVES: usize = 4;

/// The root reference and interior-node word count of a built BVH.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BuiltBvh {
    /// Root reference (`None` when empty, `Some(LEAF_BIT | addr)` for a single
    /// leaf, or `Some(addr)` for an interior node).
    pub root: Option<u32>,
    /// Number of words occupied by interior nodes at the start of the BVH
    /// (a multiple of `NODE_WORDS`), which `rebase` updates.
    pub interior_words: usize,
}

impl BuiltBvh {
    /// Rebased root word for GPU buffers (`0` when empty).
    pub fn rebased_root(self, by: u32) -> u32 {
        self.root.map_or(0, |root| root + by)
    }
}

/// How a BVH splits its nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Split {
    /// The binned surface area heuristic: a node of more than
    /// `LEAF_PRIMITIVES` splits at the cheapest of the boundaries of
    /// `SAH_BINS` equal bins of its primitives' centroid bounds along each
    /// axis, each side costed by its area times its primitives.
    SurfaceArea,
    /// PBRT 4e's EqualCounts: the longest axis of the node's bounds, at the
    /// median by centroid (`median`). A tree's size depends only on its
    /// primitive count (`words`).
    EqualCounts,
}

/// The bins along each axis of a node's centroid bounds: Wald 2007's 16.
const SAH_BINS: usize = 16;
/// The 4-wide depth from which a surface area split takes the median instead,
/// keeping tree depth bounded (32 4-ary levels equals 64 binary levels).
const MOST_SAH_DEPTH: usize = 32;

/// Where a node of `count` primitives splits at their median, or None for
/// a leaf: EqualCounts, and a surface area split that no boundary serves.
fn median(count: usize) -> Option<usize> {
    (count > LEAF_PRIMITIVES).then_some(count / 2)
}

/// The exact words an EqualCounts 4-wide BVH over `primitives` leaf records
/// of `T` takes.
pub(super) fn words<T>(primitives: usize) -> usize {
    fn counts(primitives: usize) -> (usize, usize) {
        let Some(first_mid) = median(primitives) else {
            return (0, 1);
        };
        let mut parts = [first_mid, primitives - first_mid, 0, 0];
        let mut n = 2usize;
        while n < 4 {
            // EqualCounts expands the largest splittable part by count.
            let mut best: Option<(usize, usize)> = None;
            for (i, &c) in parts[..n].iter().enumerate() {
                if c > LEAF_PRIMITIVES && best.is_none_or(|(_, bc)| c > bc) {
                    best = Some((i, c));
                }
            }
            let Some((pick, c)) = best else {
                break;
            };
            let m = c / 2;
            parts[pick] = m;
            parts[n] = c - m;
            n += 1;
        }
        let mut interior = 1usize;
        let mut leaves = 0usize;
        for &c in &parts[..n] {
            let (ci, cl) = counts(c);
            interior += ci;
            leaves += cl;
        }
        (interior, leaves)
    }
    if primitives == 0 {
        return 0;
    }
    let (interior, leaves) = counts(primitives);
    interior * NODE_WORDS + leaves + primitives * (std::mem::size_of::<T>() / 4)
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

/// A node's binary split: how many of its reordered primitives go left and
/// the bounds of each side.
type Halves = (usize, Bounds, Bounds);

/// Splits `primitives`, bounded by `bounds`, at their median by centroid
/// along its longest axis (EqualCounts), or None for a leaf.
fn split_median<T>(primitives: &mut [Primitive<T>], bounds: &Bounds) -> Option<Halves> {
    let middle = median(primitives.len())?;
    let axis = (bounds.max - bounds.min).max_position();
    primitives.select_nth_unstable_by(middle, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
    let (left, right) = primitives.split_at(middle);
    Some((middle, Bounds::of(left), Bounds::of(right)))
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
    let scale = Vec3::select(
        extent.cmpgt(Vec3::ZERO),
        SAH_BINS as f32 / extent,
        Vec3::ZERO,
    );
    let bin = |p: &Primitive<T>, axis: usize| {
        (((p.centroid[axis] - low[axis]) * scale[axis]) as usize).min(SAH_BINS - 1)
    };
    let empty = (0, Vec3::INFINITY, Vec3::NEG_INFINITY);
    let mut bins = [[empty; SAH_BINS]; 3];
    for p in primitives.iter() {
        for (axis, bins) in bins.iter_mut().enumerate() {
            if scale[axis] > 0. {
                let b = &mut bins[bin(p, axis)];
                *b = (b.0 + 1, b.1.min(p.min), b.2.max(p.max));
            }
        }
    }
    let mut best: Option<(f32, usize, usize)> = None;
    for axis in (0..3).filter(|&axis| scale[axis] > 0.) {
        let bins = &bins[axis];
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
    let Some((_, axis, first_right)) = best else {
        return split_median(primitives, bounds);
    };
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
    Some((middle, left, right))
}

/// Adds `by` to every word of the interior nodes in `interior_words` that
/// addresses the ray instance buffer: each active `children[i]` and `escape`. Unused child
/// slots (`0`) remain `0`. Because `LEAF_BIT` sits in bit 31 and BVH
/// addresses fit below it, adding `by` preserves the leaf tag on leaf child
/// references as well.
pub(super) fn rebase(interior_words: &mut [u32], by: u32) {
    debug_assert_eq!(interior_words.len() % NODE_WORDS, 0);
    for chunk in interior_words.chunks_exact_mut(NODE_WORDS) {
        let node: &mut Node = bytemuck::from_bytes_mut(bytemuck::cast_slice_mut(chunk));
        for child in &mut node.children {
            if *child != 0 {
                *child += by;
            }
        }
        node.escape += by;
    }
}

/// A leaf triangle's inline record in the ray instance buffer: precomputed `(v0, e1, e2)`
/// in model space plus its `(mesh, triangle)` identity (11 words = 44 bytes).
/// Storing positions inline eliminates dependent `mesh -> indices -> PackedVertex`
/// pointer chases during software BVH traversal.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LeafPrimitive {
    v0: [f32; 3],
    mesh: u32,
    e1: [f32; 3],
    triangle: u32,
    e2: [f32; 3],
}

impl LeafPrimitive {
    fn new(mesh: u32, triangle: u32, [a, b, c]: [Vec3; 3]) -> Self {
        Self {
            v0: a.to_array(),
            mesh,
            e1: (b - a).to_array(),
            triangle,
            e2: (c - a).to_array(),
        }
    }
}

/// One scene-wide builder for changing single-mesh positions. EqualCounts
/// has a fixed storage requirement for the life of the topology.
#[derive(Default)]
pub(super) struct DisplacedBuild {
    triangles: Vec<Primitive<LeafPrimitive>>,
    leaves: Vec<u32>,
    pub words: Vec<u32>,
}

impl DisplacedBuild {
    pub fn capacity(indices: &[u32]) -> usize {
        words::<LeafPrimitive>(indices.len() / 3)
    }

    pub fn build(&mut self, positions: &[[f32; 3]], indices: &[u32], base: u32) -> u32 {
        self.triangles.clear();
        self.triangles.extend(
            indices
                .chunks_exact(3)
                .enumerate()
                .map(|(triangle, indices)| {
                    let p = [0, 1, 2].map(|i| Vec3::from_array(positions[indices[i] as usize]));
                    Primitive::new(
                        p[0].min(p[1]).min(p[2]),
                        p[0].max(p[1]).max(p[2]),
                        LeafPrimitive::new(0, triangle as u32, p),
                    )
                }),
        );
        self.words.clear();
        append_primitives(
            &mut self.triangles,
            Split::EqualCounts,
            &mut self.words,
            &mut self.leaves,
            base,
        )
        .rebased_root(0)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn displaced_rays_reuse_portable_tree_storage() {
    let mut positions: Vec<_> = (0..768)
        .map(|i| [(i % 16) as f32, (i / 16) as f32, 0.])
        .collect();
    let indices: Vec<_> = (0..768).collect();
    let mut build = DisplacedBuild::default();
    build.build(&positions, &indices, 10);
    for (i, point) in positions.iter_mut().enumerate() {
        point[2] = (i % 17) as f32;
    }
    assert_eq!(
        crate::test_support::allocations(|| {
            build.build(&positions, &indices, 10);
        }),
        0
    );
}

/// Compact handle carried during SAH partitioning before writing inline
/// `LeafPrimitive` records once each leaf is finalized.
#[derive(Clone, Copy)]
struct TriangleRef {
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

/// Appends the QBVH4 of `meshes`' triangles to `words` by the surface area
/// heuristic, whose first word is stored at BVH word `base`, and returns
/// its root reference and interior-node word count (zero when there are no
/// triangles). The scene validated the geometry: indices name vertices and
/// positions are finite.
pub(super) fn append(meshes: &[RayMesh<'_>], words: &mut Vec<u32>, base: u32) -> BuiltBvh {
    let total: usize = meshes.iter().map(|m| m.indices.len() / 3).sum();
    let mut primitives = Vec::with_capacity(total);
    for (mesh_id, mesh) in meshes.iter().enumerate() {
        for (triangle, indices) in mesh.indices.chunks_exact(3).enumerate() {
            let p =
                [0, 1, 2].map(|i| Vec3::from_array(mesh.vertices[indices[i] as usize].position));
            primitives.push(Primitive::new(
                p[0].min(p[1]).min(p[2]),
                p[0].max(p[1]).max(p[2]),
                TriangleRef {
                    mesh: mesh_id as u32,
                    triangle: triangle as u32,
                },
            ));
        }
    }
    let mut leaf_scratch =
        Vec::with_capacity(total * (std::mem::size_of::<LeafPrimitive>() / 4 + 1));
    append_with_writer(
        &mut primitives,
        Split::SurfaceArea,
        words,
        &mut leaf_scratch,
        base,
        &mut |tri, out| {
            let mesh = &meshes[tri.mesh as usize];
            let base_idx = tri.triangle as usize * 3;
            let p0 = Vec3::from_array(mesh.vertices[mesh.indices[base_idx] as usize].position);
            let p1 = Vec3::from_array(mesh.vertices[mesh.indices[base_idx + 1] as usize].position);
            let p2 = Vec3::from_array(mesh.vertices[mesh.indices[base_idx + 2] as usize].position);
            let record = LeafPrimitive::new(tri.mesh, tri.triangle, [p0, p1, p2]);
            out.extend_from_slice(bytemuck::cast_slice(&[record]));
        },
    )
}

/// Appends the QBVH4 of `primitives`, split as `split` says, to `words`,
/// reusing `leaf_scratch` for leaf records before appending them after the
/// interior nodes (AR-14). `words`'s first word is stored at BVH word
/// `base`. Returns the root reference (`None` when empty) and the
/// interior-node word count. Their bounds are finite.
pub(super) fn append_primitives<T: bytemuck::Pod>(
    primitives: &mut [Primitive<T>],
    split: Split,
    words: &mut Vec<u32>,
    leaf_scratch: &mut Vec<u32>,
    base: u32,
) -> BuiltBvh {
    append_with_writer(
        primitives,
        split,
        words,
        leaf_scratch,
        base,
        &mut |leaf, out| out.extend_from_slice(bytemuck::cast_slice(&[*leaf])),
    )
}

fn append_with_writer<T, F: FnMut(&T, &mut Vec<u32>)>(
    primitives: &mut [Primitive<T>],
    split: Split,
    words: &mut Vec<u32>,
    leaf_scratch: &mut Vec<u32>,
    base: u32,
    write_leaf: &mut F,
) -> BuiltBvh {
    if primitives.is_empty() {
        return BuiltBvh {
            root: None,
            interior_words: 0,
        };
    }
    leaf_scratch.clear();
    let interior_start = words.len();
    let root = build(
        primitives,
        &Bounds::of(primitives),
        split,
        0,
        words,
        leaf_scratch,
        base,
        write_leaf,
    );
    let interior_words = words.len() - interior_start;
    let leaf_base = base + words.len() as u32;
    let root = if root & LEAF_BIT != 0 {
        root + leaf_base
    } else {
        for chunk in words[interior_start..].chunks_exact_mut(NODE_WORDS) {
            let node: &mut Node = bytemuck::from_bytes_mut(bytemuck::cast_slice_mut(chunk));
            for child in &mut node.children {
                if *child & LEAF_BIT != 0 {
                    *child += leaf_base;
                }
            }
        }
        root
    };
    words.extend_from_slice(leaf_scratch);
    BuiltBvh {
        root: Some(root),
        interior_words,
    }
}

/// Outward-rounded AABB corner helpers: compensate representational rounding
/// only, never enlarging triangles or query intervals.
fn round_min(v: Vec3) -> [f32; 3] {
    v.to_array().map(|c| c.next_down().max(f32::MIN))
}

fn round_max(v: Vec3) -> [f32; 3] {
    v.to_array().map(|c| c.next_up().min(f32::MAX))
}

/// Quantizes up to 4 children's bounds along one axis to 8-bit unsigned
/// normalized values relative to `(base_min, 2^(exp - 127))`, verified in
/// `f32` to conservatively enclose every active child's outward-rounded
/// bounds. Unused slots (`>= count`) are written inverted (`min=255, max=0`).
fn quantize_axis(child_min: &[f32; 4], child_max: &[f32; 4], count: usize) -> (f32, u8, u32, u32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..count {
        lo = lo.min(child_min[i]);
        hi = hi.max(child_max[i]);
    }
    let span = f64::from(hi) - f64::from(lo);
    let mut exp: u32 = if span <= 0.0 {
        0
    } else {
        let s32 = (span as f32).min(f32::MAX);
        let bits = s32.to_bits();
        let e = bits >> 23;
        let mantissa = bits & 0x007f_ffff;
        let needed = if mantissa == 0 { e } else { e + 1 };
        needed.clamp(1, 254)
    };
    while exp < 254 {
        let scale = if exp == 0 {
            0.0f32
        } else {
            f32::from_bits(exp << 23)
        };
        if lo + scale >= hi {
            break;
        }
        exp = if exp == 0 { 1 } else { exp + 1 };
    }
    let scale = if exp == 0 {
        0.0f32
    } else {
        f32::from_bits(exp << 23)
    };
    let inv_scale = if scale > 0.0 {
        255.0f64 / f64::from(scale)
    } else {
        0.0
    };
    let mut qmin_word = 0u32;
    let mut qmax_word = 0u32;
    for i in 0..4 {
        let (qlo, qhi) = if i < count {
            let mut qlo = if scale > 0.0 {
                ((f64::from(child_min[i]) - f64::from(lo)) * inv_scale)
                    .floor()
                    .clamp(0.0, 255.0) as u32
            } else {
                0
            };
            while qlo > 0 && lo + (qlo as f32 / 255.0) * scale > child_min[i] {
                qlo -= 1;
            }
            let mut qhi = if scale > 0.0 {
                ((f64::from(child_max[i]) - f64::from(lo)) * inv_scale)
                    .ceil()
                    .clamp(0.0, 255.0) as u32
            } else {
                0
            };
            while qhi < 255 && lo + (qhi as f32 / 255.0) * scale < child_max[i] {
                qhi += 1;
            }
            (qlo, qhi)
        } else {
            (255u32, 0u32)
        };
        qmin_word |= qlo << (i * 8);
        qmax_word |= qhi << (i * 8);
    }
    (lo, exp as u8, qmin_word, qmax_word)
}

/// Splits `primitives` once according to `split` and `depth`.
fn split_once<T>(
    primitives: &mut [Primitive<T>],
    bounds: &Bounds,
    split: Split,
    depth: usize,
) -> Option<Halves> {
    match split {
        Split::SurfaceArea if depth < MOST_SAH_DEPTH => split_surface_area(primitives, bounds),
        _ => split_median(primitives, bounds),
    }
}

/// Builds a 4-wide subtree over `primitives`, bounded by `bounds`, `depth`
/// below the root. Returns its child reference: an absolute interior-node
/// word address, or `LEAF_BIT | relative_leaf_offset` into `leaf_scratch`.
#[allow(clippy::too_many_arguments)]
fn build<T, F: FnMut(&T, &mut Vec<u32>)>(
    primitives: &mut [Primitive<T>],
    bounds: &Bounds,
    split: Split,
    depth: usize,
    words: &mut Vec<u32>,
    leaf_scratch: &mut Vec<u32>,
    base: u32,
    write_leaf: &mut F,
) -> u32 {
    let Some((first_mid, lb, rb)) = split_once(primitives, bounds, split, depth) else {
        let leaf_offset = leaf_scratch.len() as u32;
        leaf_scratch.push(primitives.len() as u32);
        for p in primitives.iter() {
            write_leaf(&p.leaf, leaf_scratch);
        }
        return LEAF_BIT | leaf_offset;
    };
    // Expand up to 4 children in place by repeatedly splitting the best
    // splittable child (largest surface area for SAH, largest count for
    // EqualCounts) into two contiguous sub-ranges.
    let mut parts: [(Range<usize>, Bounds); 4] = [
        (0..first_mid, lb),
        (first_mid..primitives.len(), rb),
        (0..0, Bounds::EMPTY),
        (0..0, Bounds::EMPTY),
    ];
    let mut n_parts = 2usize;
    while n_parts < 4 {
        let mut pick: Option<(usize, f32)> = None;
        for (i, (range, b)) in parts[..n_parts].iter().enumerate() {
            if range.len() <= LEAF_PRIMITIVES {
                continue;
            }
            let score = match split {
                Split::SurfaceArea => half_area(b.min, b.max),
                Split::EqualCounts => range.len() as f32,
            };
            if pick.is_none_or(|(_, best)| score > best) {
                pick = Some((i, score));
            }
        }
        let Some((idx, _)) = pick else {
            break;
        };
        let range = parts[idx].0.clone();
        let sub_bounds = parts[idx].1;
        let Some((mid, sl, sr)) =
            split_once(&mut primitives[range.clone()], &sub_bounds, split, depth)
        else {
            break;
        };
        let split_at = range.start + mid;
        parts[idx] = (range.start..split_at, sl);
        parts[n_parts] = (split_at..range.end, sr);
        n_parts += 1;
    }

    let at = words.len();
    words.resize(at + NODE_WORDS, 0);
    let mut children = [0u32; 4];
    let mut cmin = [[0.0f32; 4]; 3];
    let mut cmax = [[0.0f32; 4]; 3];
    for i in 0..n_parts {
        let (range, b) = &parts[i];
        let rmin = round_min(b.min);
        let rmax = round_max(b.max);
        for axis in 0..3 {
            cmin[axis][i] = rmin[axis];
            cmax[axis][i] = rmax[axis];
        }
        children[i] = build(
            &mut primitives[range.clone()],
            b,
            split,
            depth + 1,
            words,
            leaf_scratch,
            base,
            write_leaf,
        );
    }
    let (bx, ex, qmin_x, qmax_x) = quantize_axis(&cmin[0], &cmax[0], n_parts);
    let (by, ey, qmin_y, qmax_y) = quantize_axis(&cmin[1], &cmax[1], n_parts);
    let (bz, ez, qmin_z, qmax_z) = quantize_axis(&cmin[2], &cmax[2], n_parts);
    let node = Node {
        base_min: [bx, by, bz],
        exponents: u32::from(ex) | (u32::from(ey) << 8) | (u32::from(ez) << 16),
        qmin: [qmin_x, qmin_y, qmin_z],
        escape: base + words.len() as u32,
        qmax: [qmax_x, qmax_y, qmax_z],
        padding: 0,
        children,
    };
    words[at..at + NODE_WORDS].copy_from_slice(bytemuck::cast_slice(&[node]));
    base + at as u32
}

/// The WGSL twins of the node and leaf primitive records, in bytes.
#[cfg(test)]
pub(super) fn layout() -> [(&'static str, usize); 13] {
    use std::mem::{offset_of, size_of};
    [
        ("SCENE_BVH_NODE_WORDS", size_of::<Node>()),
        ("SCENE_BVH_NODE_BASE_MIN", offset_of!(Node, base_min)),
        ("SCENE_BVH_NODE_EXPONENTS", offset_of!(Node, exponents)),
        ("SCENE_BVH_NODE_QMIN", offset_of!(Node, qmin)),
        ("SCENE_BVH_NODE_ESCAPE", offset_of!(Node, escape)),
        ("SCENE_BVH_NODE_QMAX", offset_of!(Node, qmax)),
        ("SCENE_BVH_NODE_CHILDREN", offset_of!(Node, children)),
        ("SCENE_BVH_PRIMITIVE_WORDS", size_of::<LeafPrimitive>()),
        ("SCENE_BVH_PRIMITIVE_V0", offset_of!(LeafPrimitive, v0)),
        ("SCENE_BVH_PRIMITIVE_MESH", offset_of!(LeafPrimitive, mesh)),
        ("SCENE_BVH_PRIMITIVE_E1", offset_of!(LeafPrimitive, e1)),
        (
            "SCENE_BVH_PRIMITIVE_TRIANGLE",
            offset_of!(LeafPrimitive, triangle),
        ),
        ("SCENE_BVH_PRIMITIVE_E2", offset_of!(LeafPrimitive, e2)),
    ]
}

#[cfg(test)]
mod tests {
    use super::{
        LEAF_BIT, LEAF_PRIMITIVES, NODE_WORDS, Node, Primitive, RayMesh, Split, append,
        append_primitives, rebase,
    };
    use crate::asset::Vertex;
    use crate::scene::mesh_ranges::MeshRanges;
    use glam::Vec3;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Decodes child `slot`'s quantized bounds from `node` exactly as the GPU
    /// shader unpacks them via `unpack4x8unorm`.
    fn decoded_child_bounds(node: &Node, slot: usize) -> [Vec3; 2] {
        let mut lo = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        for axis in 0..3 {
            let exp = (node.exponents >> (axis * 8)) & 0xff;
            let scale = if exp == 0 {
                0.0f32
            } else {
                f32::from_bits(exp << 23)
            };
            let qlo = ((node.qmin[axis] >> (slot * 8)) & 0xff) as f32 / 255.0;
            let qhi = ((node.qmax[axis] >> (slot * 8)) & 0xff) as f32 / 255.0;
            lo[axis] = node.base_min[axis] + qlo * scale;
            hi[axis] = node.base_min[axis] + qhi * scale;
        }
        [Vec3::from(lo), Vec3::from(hi)]
    }

    /// Checks the subtree referenced by `node_ref` conservatively encloses
    /// every primitive beneath it after 8-bit quantization, counts each leaf
    /// record in `seen`, and validates interior-node preorder and `escape`
    /// invariants.
    fn check_subtree(
        words: &[u32],
        interior_words: usize,
        node_ref: u32,
        bounds: [Vec3; 2],
        primitives: &[[Vec3; 2]],
        seen: &mut [u32],
    ) -> Option<usize> {
        if node_ref & LEAF_BIT != 0 {
            let addr = (node_ref & !LEAF_BIT) as usize;
            assert!(
                addr >= interior_words && addr < words.len(),
                "leaf {addr} lies in leaf section [{interior_words}..{})",
                words.len()
            );
            let count = words[addr] as usize;
            assert!(
                (1..=LEAF_PRIMITIVES).contains(&count),
                "leaf at {addr} holds {count}"
            );
            for &index in &words[addr + 1..addr + 1 + count] {
                let [p_min, p_max] = primitives[index as usize];
                assert!(
                    p_min.cmpge(bounds[0]).all() && p_max.cmple(bounds[1]).all(),
                    "leaf at {addr} quantized bounds {:?} enclose primitive {index} {:?}",
                    bounds,
                    [p_min, p_max]
                );
                seen[index as usize] += 1;
            }
            return None;
        }
        let at = node_ref as usize;
        assert!(
            at + NODE_WORDS <= interior_words,
            "interior node {at} lies within interior section {interior_words}"
        );
        let node: Node = *bytemuck::from_bytes(bytemuck::cast_slice(&words[at..at + NODE_WORDS]));
        let escape = node.escape as usize;
        assert!(
            escape >= at + NODE_WORDS && escape <= interior_words,
            "node at {at} escapes forward within interior section"
        );
        let mut cursor = at + NODE_WORDS;
        let mut active = 0;
        for slot in 0..4 {
            let child = node.children[slot];
            if child == 0 {
                continue;
            }
            active += 1;
            let child_bounds = decoded_child_bounds(&node, slot);
            if child & LEAF_BIT == 0 {
                assert_eq!(
                    child as usize, cursor,
                    "node at {at} slot {slot} interior child follows previous subtree"
                );
                cursor =
                    check_subtree(words, interior_words, child, child_bounds, primitives, seen)
                        .unwrap();
            } else {
                check_subtree(words, interior_words, child, child_bounds, primitives, seen);
            }
        }
        assert!(
            active >= 2,
            "interior node at {at} has at least 2 active children"
        );
        assert_eq!(cursor, escape, "node at {at} escapes past its children");
        Some(escape)
    }

    // Plausible defects: a split's partition that drops or repeats a
    // primitive; a leaf of more than LEAF_PRIMITIVES; quantized child bounds
    // that shrink inside any primitive beneath them; an interior child not
    // placed in preorder or an escape that does not lead past its interior
    // subtree; or an EqualCounts QBVH4 larger than `words` says.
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
                        0 => Vec3::new(60. * random(), 0.01, 0.4),
                        1 => Vec3::new(0.2, 8. * random(), 30. * random()),
                        2 => Vec3::splat(0.05),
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
            let mut scratch = Vec::new();
            let built = append_primitives(&mut primitives, split, &mut words, &mut scratch, 0);
            if split == Split::EqualCounts {
                assert_eq!(words.len(), super::words::<u32>(count), "{count}");
            }
            let mut seen = vec![0; count];
            let everything = [Vec3::splat(f32::MIN), Vec3::splat(f32::MAX)];
            let end = check_subtree(
                &words,
                built.interior_words,
                built.root.unwrap(),
                everything,
                &bounds,
                &mut seen,
            );
            if count <= LEAF_PRIMITIVES {
                assert_eq!(built.interior_words, 0);
                assert_eq!(built.root, Some(LEAF_BIT));
                assert_eq!(end, None);
            } else {
                assert_eq!(built.root, Some(0));
                assert_eq!(
                    end,
                    Some(built.interior_words),
                    "{split:?} {count}: the root's escape ends the interior nodes"
                );
            }
            assert!(seen.iter().all(|&n| n == 1), "{split:?} {count}: {seen:?}");
        }
    }

    // Plausible defects: a rebase that misses a child or escape address,
    // turns an unused `0` child slot non-zero, clobbers LEAF_BIT, or touches
    // leaf primitive words.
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
        for subset in [&rays[..1], &rays[..]] {
            for base in [1, 4096, 0x00ab_cdef] {
                let mut in_place = Vec::new();
                let placed = append(subset, &mut in_place, base);
                let mut rebased = Vec::new();
                let from_zero = append(subset, &mut rebased, 0);
                rebase(&mut rebased[..from_zero.interior_words], base);
                assert_eq!(from_zero.rebased_root(base), placed.rebased_root(0));
                assert_eq!(from_zero.interior_words, placed.interior_words);
                assert_eq!(rebased, in_place, "base {base}");
            }
        }
    }
}
