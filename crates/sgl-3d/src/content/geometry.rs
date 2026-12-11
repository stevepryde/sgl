//! CPU triangle extraction, ray intersections, and a 4-wide SAH BVH for
//! caller-owned scene geometry.
use super::asset::CpuMesh;
use glam::{Vec3, Vec4};
use std::ops::Range;

/// Maximum triangles held in one BVH leaf.
const LEAF_CAP: usize = 4;
/// Bins along each axis of centroid bounds for binned SAH construction
/// (Wald 2007, "On fast construction of SAH-based bounding volume hierarchies").
const SAH_BINS: usize = 16;
/// 4-wide depth at which SAH construction switches to median splits so tree
/// depth stays strictly bounded.
const MAX_DEPTH: usize = 32;
/// Fixed traversal stack capacity (zero heap allocations during traversal,
/// AR-14). 32 SAH levels plus at most 14 4-ary median levels (`4^14 * 4 = 2^30`,
/// exceeding `MAX_TRIANGLES`) yields at most 46 interior levels; pop-less
/// descent pushes at most 3 siblings per level (`3 * 46 = 138 <= 144`).
const STACK_CAP: usize = 144;
/// Bit 31 of a child handle marks a leaf `(start, count)`; otherwise it names
/// an interior `Node4` index.
const LEAF_BIT: u32 = 1 << 31;
/// Sentinel for an unused slot in `Node4::children`.
const CHILD_EMPTY: u32 = u32::MAX;
/// Maximum triangles addressable by the 29-bit leaf start offset while keeping
/// `CHILD_EMPTY` disjoint from any valid leaf handle.
const MAX_TRIANGLES: usize = (1 << 29) - 1;
/// Conservative `t_max` multiplier per Ize 2013 ("Robust BVH Ray Traversal") /
/// PBRT 4e (`1 + 2 * gamma(3) ≈ 1 + 3 * f32::EPSILON`).
const T_MAX_PAD: f32 = 1.0 + 3.0 * f32::EPSILON;
/// Conservative `t_near` multiplier so rounding in `(b - o) * inv_dir` never
/// falsely prunes a box whose true entry lies inside `closest`.
const T_NEAR_PAD: f32 = 1.0 - 3.0 * f32::EPSILON;

fn mesh_triangles(meshes: &[CpuMesh]) -> impl Iterator<Item = [Vec3; 3]> + '_ {
    meshes.iter().flat_map(|m| {
        m.indices.as_chunks::<3>().0.iter().map(|i| {
            [
                Vec3::from_array(m.vertices[i[0] as usize].position),
                Vec3::from_array(m.vertices[i[1] as usize].position),
                Vec3::from_array(m.vertices[i[2] as usize].position),
            ]
        })
    })
}

/// Expand valid triangle-list mesh indices into positions for geometric queries.
///
/// Indices must address existing vertices. Incomplete trailing index groups are
/// ignored, matching triangle-list topology. No material sidedness is applied.
pub fn triangles(meshes: &[CpuMesh]) -> Vec<[Vec3; 3]> {
    mesh_triangles(meshes).collect()
}

/// Squared determinant cutoff `1e-12 * |e1|^2 * |e2|^2` in `f64` (zero `sqrt`),
/// avoiding `f32` underflow below ~1e-7 m and `f32` overflow above ~1.8e9 m.
#[inline]
fn det_cutoff_sq(e1: Vec3, e2: Vec3) -> f64 {
    1e-12 * f64::from(e1.length_squared()) * f64::from(e2.length_squared())
}

/// Two-sided Möller–Trumbore ray-triangle intersection returning a hit
/// distance in `(0, closest)`.
#[inline]
fn hit_triangle(
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    det_cutoff_sq: f64,
    origin: Vec3,
    ray: Vec3,
    closest: f32,
) -> Option<f32> {
    let p = ray.cross(e2);
    let det = e1.dot(p);
    // |det| is |e1 x e2| times the cosine between the unit ray and the
    // triangle's normal, so the squared cutoff scales with the edges and
    // misses the same rays at any size: a degenerate triangle, or a ray within
    // about 0.00006° of a right-angled triangle's plane.
    let det64 = f64::from(det);
    if !det64.is_finite() || !det_cutoff_sq.is_finite() || det64 * det64 <= det_cutoff_sq {
        return None;
    }
    let inv = 1.0 / det;
    let t = origin - a;
    let u = t.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = t.cross(e1);
    let v = ray.dot(q) * inv;
    if !(0.0..=1.0).contains(&v) || u + v > 1.0 {
        return None;
    }
    let distance = e2.dot(q) * inv;
    (distance > 0.0 && distance < closest).then_some(distance)
}

/// Return the nearest positive, two-sided ray intersection, bounded by `max`.
///
/// `ray` must be a unit direction for the result to be a distance in world units.
/// Hits at the origin are ignored; a missed ray returns `max`. These CPU queries
/// do not account for material visibility or transparency.
pub fn obstructed_distance(triangles: &[[Vec3; 3]], origin: Vec3, ray: Vec3, max: f32) -> f32 {
    if max <= 0.0 || max.is_nan() || !origin.is_finite() || !ray.is_finite() || ray == Vec3::ZERO {
        return max;
    }
    let mut closest = max;
    for &[a, b, c] in triangles {
        let e1 = b - a;
        let e2 = c - a;
        if let Some(distance) = hit_triangle(a, e1, e2, det_cutoff_sq(e1, e2), origin, ray, closest)
        {
            closest = distance;
        }
    }
    closest
}

#[derive(Clone, Copy, Debug)]
struct PrecomputedTri {
    a: Vec3,
    e1: Vec3,
    e2: Vec3,
    det_cutoff_sq: f64,
}

/// Unquantized 4-wide BVH interior node storing child AABBs in SoA `Vec4`
/// layout for simultaneous 4-lane slab tests.
#[derive(Clone, Copy, Debug)]
struct Node4 {
    min_x: Vec4,
    max_x: Vec4,
    min_y: Vec4,
    max_y: Vec4,
    min_z: Vec4,
    max_z: Vec4,
    children: [u32; 4],
}

impl Node4 {
    const EMPTY: Self = Self {
        min_x: Vec4::ZERO,
        max_x: Vec4::ZERO,
        min_y: Vec4::ZERO,
        max_y: Vec4::ZERO,
        min_z: Vec4::ZERO,
        max_z: Vec4::ZERO,
        children: [CHILD_EMPTY; 4],
    };
}

#[derive(Clone, Copy)]
struct BuildPrim {
    min: Vec3,
    max: Vec3,
    centroid: Vec3,
    tri: PrecomputedTri,
}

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

    #[inline]
    fn add(&mut self, p: &BuildPrim) {
        self.min = self.min.min(p.min);
        self.max = self.max.max(p.max);
        self.centroid_min = self.centroid_min.min(p.centroid);
        self.centroid_max = self.centroid_max.max(p.centroid);
    }

    fn of(prims: &[BuildPrim]) -> Self {
        let mut bounds = Self::EMPTY;
        for p in prims {
            bounds.add(p);
        }
        bounds
    }
}

#[derive(Clone, Copy)]
struct StackEntry {
    node: u32,
    t_near: f32,
}

#[inline]
fn encode_leaf(start: usize, count: usize) -> u32 {
    debug_assert!((1..=LEAF_CAP).contains(&count));
    debug_assert!(start + count <= MAX_TRIANGLES);
    LEAF_BIT | (((count - 1) as u32) << 29) | (start as u32)
}

#[inline]
fn decode_leaf(handle: u32) -> (usize, usize) {
    let count = (((handle >> 29) & 0x3) + 1) as usize;
    let start = (handle & 0x1FFF_FFFF) as usize;
    (start, count)
}

#[inline]
fn half_area(min: Vec3, max: Vec3) -> f32 {
    let extent = (max - min).max(Vec3::ZERO);
    extent.x * extent.y + extent.y * extent.z + extent.z * extent.x
}

#[inline]
fn round_min(v: Vec3) -> Vec3 {
    Vec3::from_array(v.to_array().map(|c| c.next_down().max(f32::MIN)))
}

#[inline]
fn round_max(v: Vec3) -> Vec3 {
    Vec3::from_array(v.to_array().map(|c| c.next_up().min(f32::MAX)))
}

type Halves = (usize, Bounds, Bounds);

fn split_median(prims: &mut [BuildPrim], bounds: &Bounds) -> Option<Halves> {
    if prims.len() <= LEAF_CAP {
        return None;
    }
    let middle = prims.len() / 2;
    let axis = (bounds.max - bounds.min).max_position();
    prims.select_nth_unstable_by(middle, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
    let (left, right) = prims.split_at(middle);
    Some((middle, Bounds::of(left), Bounds::of(right)))
}

fn split_surface_area(prims: &mut [BuildPrim], bounds: &Bounds) -> Option<Halves> {
    let count = prims.len();
    if count <= LEAF_CAP {
        return None;
    }
    let low = bounds.centroid_min;
    let extent = bounds.centroid_max - low;
    let scale = Vec3::from_array([0, 1, 2].map(|axis| {
        let s = SAH_BINS as f32 / extent[axis];
        if extent[axis] > 0.0 && s.is_finite() {
            s
        } else {
            0.0
        }
    }));
    let bin = |p: &BuildPrim, axis: usize| {
        (((p.centroid[axis] - low[axis]) * scale[axis]) as usize).min(SAH_BINS - 1)
    };
    let empty = (0usize, Vec3::INFINITY, Vec3::NEG_INFINITY);
    let mut bins = [[empty; SAH_BINS]; 3];
    for p in prims.iter() {
        for (axis, axis_bins) in bins.iter_mut().enumerate() {
            if scale[axis] > 0.0 {
                let b = &mut axis_bins[bin(p, axis)];
                *b = (b.0 + 1, b.1.min(p.min), b.2.max(p.max));
            }
        }
    }
    let mut best: Option<(f32, usize, usize)> = None;
    for (axis, axis_bins) in bins.iter().enumerate() {
        if scale[axis] <= 0.0 {
            continue;
        }
        let mut left = [(0usize, 0.0f32); SAH_BINS];
        let mut sweep = empty;
        for (at, b) in axis_bins.iter().enumerate().take(SAH_BINS - 1) {
            sweep = (sweep.0 + b.0, sweep.1.min(b.1), sweep.2.max(b.2));
            left[at + 1] = (sweep.0, half_area(sweep.1, sweep.2));
        }
        let mut sweep = empty;
        for at in (1..SAH_BINS).rev() {
            let b = axis_bins[at];
            sweep = (sweep.0 + b.0, sweep.1.min(b.1), sweep.2.max(b.2));
            let (left_count, left_area) = left[at];
            if left_count == 0 || sweep.0 == 0 {
                continue;
            }
            let cost = left_area * left_count as f32 + half_area(sweep.1, sweep.2) * sweep.0 as f32;
            if cost.is_finite() && best.is_none_or(|(least, ..)| cost < least) {
                best = Some((cost, axis, at));
            }
        }
    }
    let Some((_, axis, first_right)) = best else {
        return split_median(prims, bounds);
    };
    let (mut left, mut right) = (Bounds::EMPTY, Bounds::EMPTY);
    let mut middle = 0usize;
    for at in 0..count {
        let p = prims[at];
        if bin(&p, axis) < first_right {
            left.add(&p);
            prims.swap(middle, at);
            middle += 1;
        } else {
            right.add(&p);
        }
    }
    if middle == 0 || middle == count {
        return split_median(prims, bounds);
    }
    Some((middle, left, right))
}

fn split_once(prims: &mut [BuildPrim], bounds: &Bounds, depth: usize) -> Option<Halves> {
    if depth < MAX_DEPTH {
        split_surface_area(prims, bounds)
    } else {
        split_median(prims, bounds)
    }
}

fn build_node(
    prims: &mut [BuildPrim],
    bounds: &Bounds,
    depth: usize,
    nodes: &mut Vec<Node4>,
    out_tris: &mut Vec<PrecomputedTri>,
) -> u32 {
    let Some((first_mid, lb, rb)) = split_once(prims, bounds, depth) else {
        let start = out_tris.len();
        out_tris.extend(prims.iter().map(|p| p.tri));
        return encode_leaf(start, prims.len());
    };

    let mut parts: [(Range<usize>, Bounds); 4] = [
        (0..first_mid, lb),
        (first_mid..prims.len(), rb),
        (0..0, Bounds::EMPTY),
        (0..0, Bounds::EMPTY),
    ];
    let mut n_parts = 2usize;
    while n_parts < 4 {
        let mut pick: Option<(usize, f32)> = None;
        for (i, (range, b)) in parts[..n_parts].iter().enumerate() {
            if range.len() <= LEAF_CAP {
                continue;
            }
            let score = if depth < MAX_DEPTH {
                half_area(b.min, b.max)
            } else {
                range.len() as f32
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
        let Some((mid, sl, sr)) = split_once(&mut prims[range.clone()], &sub_bounds, depth) else {
            break;
        };
        let split_at = range.start + mid;
        parts[idx] = (range.start..split_at, sl);
        parts[n_parts] = (split_at..range.end, sr);
        n_parts += 1;
    }

    let node_idx = nodes.len();
    nodes.push(Node4::EMPTY);

    let mut min_x = [0.0f32; 4];
    let mut max_x = [0.0f32; 4];
    let mut min_y = [0.0f32; 4];
    let mut max_y = [0.0f32; 4];
    let mut min_z = [0.0f32; 4];
    let mut max_z = [0.0f32; 4];
    let mut children = [CHILD_EMPTY; 4];

    for (i, (range, b)) in parts[..n_parts].iter().enumerate() {
        let lo = round_min(b.min);
        let hi = round_max(b.max);
        min_x[i] = lo.x;
        max_x[i] = hi.x;
        min_y[i] = lo.y;
        max_y[i] = hi.y;
        min_z[i] = lo.z;
        max_z[i] = hi.z;
        children[i] = build_node(&mut prims[range.clone()], b, depth + 1, nodes, out_tris);
    }

    nodes[node_idx] = Node4 {
        min_x: Vec4::from_array(min_x),
        max_x: Vec4::from_array(max_x),
        min_y: Vec4::from_array(min_y),
        max_y: Vec4::from_array(max_y),
        min_z: Vec4::from_array(min_z),
        max_z: Vec4::from_array(max_z),
        children,
    };
    node_idx as u32
}

/// 4-wide per-axis ray-slab interval `(t_min, t_max)`.
///
/// When `inv_dir` is non-finite (`ray[axis] == 0.0` or subnormal), evaluates
/// `bmin <= origin <= bmax` directly instead of computing `0.0 * inf = NaN`.
#[inline]
fn slab_axis(bmin: Vec4, bmax: Vec4, origin: f32, inv_dir: f32) -> (Vec4, Vec4) {
    let o = Vec4::splat(origin);
    if inv_dir.is_finite() {
        let inv = Vec4::splat(inv_dir);
        let t0 = (bmin - o) * inv;
        let t1 = (bmax - o) * inv;
        (t0.min(t1), t0.max(t1))
    } else {
        let inside = o.cmpge(bmin) & o.cmple(bmax);
        (
            Vec4::select(inside, Vec4::NEG_INFINITY, Vec4::INFINITY),
            Vec4::select(inside, Vec4::INFINITY, Vec4::NEG_INFINITY),
        )
    }
}

/// 4-wide SAH bounding volume hierarchy for CPU ray queries against static
/// triangle geometry.
///
/// Built once from a triangle list or [`CpuMesh`] slice and queried with
/// [`TriangleBvh::obstructed_distance`] with zero heap allocations per ray.
/// Degenerate (zero-edge-length) and non-finite triangles that can never hit
/// are skipped at build time.
#[derive(Clone, Debug, Default)]
pub struct TriangleBvh {
    nodes: Vec<Node4>,
    triangles: Vec<PrecomputedTri>,
    root: Option<u32>,
}

impl TriangleBvh {
    /// Build a 4-wide SAH BVH over `triangles`, omitting degenerate and
    /// non-finite triangles that can never be hit.
    pub fn new(triangles: &[[Vec3; 3]]) -> Self {
        Self::from_iter_with_capacity(triangles.iter().copied(), triangles.len())
    }

    /// Build a 4-wide SAH BVH directly from triangle-list meshes without an
    /// intermediate expanded triangle buffer.
    pub fn from_meshes(meshes: &[CpuMesh]) -> Self {
        let capacity = meshes.iter().map(|m| m.indices.len() / 3).sum();
        Self::from_iter_with_capacity(mesh_triangles(meshes), capacity)
    }

    fn from_iter_with_capacity(iter: impl Iterator<Item = [Vec3; 3]>, capacity: usize) -> Self {
        let mut prims = Vec::with_capacity(capacity);
        for [a, b, c] in iter {
            if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                continue;
            }
            let e1 = b - a;
            let e2 = c - a;
            if !e1.is_finite() || !e2.is_finite() {
                continue;
            }
            let cutoff_sq = det_cutoff_sq(e1, e2);
            if !cutoff_sq.is_finite() || cutoff_sq == 0.0 {
                continue;
            }
            let min = a.min(b).min(c);
            let max = a.max(b).max(c);
            let centroid = min * 0.5 + max * 0.5;
            prims.push(BuildPrim {
                min,
                max,
                centroid,
                tri: PrecomputedTri {
                    a,
                    e1,
                    e2,
                    det_cutoff_sq: cutoff_sq,
                },
            });
        }
        if prims.is_empty() {
            return Self::default();
        }
        assert!(
            prims.len() <= MAX_TRIANGLES,
            "TriangleBvh supports at most {MAX_TRIANGLES} valid triangles"
        );
        if prims.len() <= LEAF_CAP {
            let triangles: Vec<_> = prims.into_iter().map(|p| p.tri).collect();
            let root = encode_leaf(0, triangles.len());
            return Self {
                nodes: Vec::new(),
                triangles,
                root: Some(root),
            };
        }
        let mut nodes = Vec::with_capacity(prims.len() / LEAF_CAP + 1);
        let mut out_tris = Vec::with_capacity(prims.len());
        let root_bounds = Bounds::of(&prims);
        let root = build_node(&mut prims, &root_bounds, 0, &mut nodes, &mut out_tris);
        Self {
            nodes,
            triangles: out_tris,
            root: Some(root),
        }
    }

    /// Return whether the BVH contains no valid indexed triangles.
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// Return the number of valid indexed triangles in the BVH.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Return the nearest positive, two-sided ray intersection, bounded by `max`.
    ///
    /// Matches [`obstructed_distance`] on the same triangle set without heap
    /// allocations during traversal.
    pub fn obstructed_distance(&self, origin: Vec3, ray: Vec3, max: f32) -> f32 {
        if max <= 0.0
            || max.is_nan()
            || !origin.is_finite()
            || !ray.is_finite()
            || ray == Vec3::ZERO
        {
            return max;
        }
        let Some(root) = self.root else {
            return max;
        };
        let mut closest = max;
        if root & LEAF_BIT != 0 {
            let (start, count) = decode_leaf(root);
            for tri in &self.triangles[start..start + count] {
                if let Some(distance) = hit_triangle(
                    tri.a,
                    tri.e1,
                    tri.e2,
                    tri.det_cutoff_sq,
                    origin,
                    ray,
                    closest,
                ) {
                    closest = distance;
                }
            }
            return closest;
        }

        let inv_dir = Vec3::new(1.0 / ray.x, 1.0 / ray.y, 1.0 / ray.z);
        let pad_max = Vec4::splat(T_MAX_PAD);
        let pad_near = Vec4::splat(T_NEAR_PAD);
        let mut stack = [StackEntry {
            node: 0,
            t_near: 0.0,
        }; STACK_CAP];
        let mut sp = 0usize;
        let mut current = root;

        loop {
            if current & LEAF_BIT != 0 {
                let (start, count) = decode_leaf(current);
                for tri in &self.triangles[start..start + count] {
                    if let Some(distance) = hit_triangle(
                        tri.a,
                        tri.e1,
                        tri.e2,
                        tri.det_cutoff_sq,
                        origin,
                        ray,
                        closest,
                    ) {
                        closest = distance;
                    }
                }
            } else {
                let node = &self.nodes[current as usize];
                let (tx_min, tx_max) = slab_axis(node.min_x, node.max_x, origin.x, inv_dir.x);
                let (ty_min, ty_max) = slab_axis(node.min_y, node.max_y, origin.y, inv_dir.y);
                let (tz_min, tz_max) = slab_axis(node.min_z, node.max_z, origin.z, inv_dir.z);

                let t_near_raw = tx_min.max(ty_min).max(tz_min).max(Vec4::ZERO);
                let t_far = tx_max.min(ty_max).min(tz_max) * pad_max;
                let t_near = t_near_raw * pad_near;
                let hit_mask = t_near_raw.cmple(t_far) & t_near.cmplt(Vec4::splat(closest));
                let mask = hit_mask.bitmask();

                if mask != 0 {
                    let t_arr = t_near.to_array();
                    let mut hits = [(0u32, 0.0f32); 4];
                    let mut hit_count = 0usize;
                    for (i, (&child, &t)) in node.children.iter().zip(&t_arr).enumerate() {
                        if child != CHILD_EMPTY && (mask & (1 << i)) != 0 {
                            hits[hit_count] = (child, t);
                            hit_count += 1;
                        }
                    }
                    if hit_count > 0 {
                        // Sort descending (far-to-near) so the nearest child
                        // descends immediately and siblings pop near-to-far.
                        for i in 1..hit_count {
                            let key = hits[i];
                            let mut j = i;
                            while j > 0 && hits[j - 1].1 < key.1 {
                                hits[j] = hits[j - 1];
                                j -= 1;
                            }
                            hits[j] = key;
                        }
                        for &(child, t) in &hits[..hit_count - 1] {
                            debug_assert!(sp < STACK_CAP);
                            stack[sp] = StackEntry {
                                node: child,
                                t_near: t,
                            };
                            sp += 1;
                        }
                        current = hits[hit_count - 1].0;
                        continue;
                    }
                }
            }

            let mut next = None;
            while sp > 0 {
                sp -= 1;
                let entry = stack[sp];
                if entry.t_near < closest {
                    next = Some(entry.node);
                    break;
                }
            }
            match next {
                Some(node) => current = node,
                None => break,
            }
        }

        closest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::Vertex;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn indexed_surfaces_return_the_nearest_hit_from_either_side() {
        let meshes: Vec<_> = [5.0, 2.0]
            .into_iter()
            .map(|z| CpuMesh {
                vertices: [[0., 0., z], [1., 0., z], [1., 1., z], [0., 1., z]]
                    .map(|position| Vertex {
                        uv1: [0.0; 2],
                        tangent: [0.0; 4],
                        lightmap_bounds: [0., 0., 1., 1.],
                        lightmap_uv: [0.; 2],
                        position,
                        normal: [0., 0., 1.],
                        uv: [0.; 2],
                        color: [1.; 4],
                    })
                    .into(),
                indices: vec![2, 0, 1, 2, 3, 0],
                material: 0,
                deformation: Default::default(),
            })
            .collect();
        let faces = triangles(&meshes);
        // Two squares at z=2 and z=5. Rays sample both triangles of each square;
        // the expected distances follow directly from these planes.
        for (x, y) in [(0.25, 0.75), (0.75, 0.25)] {
            let origin = Vec3::new(x, y, 0.);
            assert!((obstructed_distance(&faces, origin, Vec3::Z, 10.) - 2.).abs() < 1e-6);
            assert!(
                (obstructed_distance(&faces, origin + Vec3::Z * 6., -Vec3::Z, 10.) - 1.).abs()
                    < 1e-6
            );
            assert_eq!(obstructed_distance(&faces, origin, -Vec3::Z, 10.), 10.);
            assert_eq!(obstructed_distance(&faces, origin, Vec3::X, 10.), 10.);
            assert_eq!(obstructed_distance(&faces, origin, Vec3::Z, 1.), 1.);
        }
        assert_eq!(
            obstructed_distance(&faces, Vec3::new(2., 2., 0.), Vec3::Z, 10.),
            10.
        );
    }

    // Defect: a cutoff on the determinant that ignores the triangle's size,
    // dropping every hit on a small one. A ray head-on through a triangle
    // with half-millimetre legs in the plane z = 2 hits it 2 units away.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_millimetre_triangle_is_hit_head_on() {
        let faces = [[
            Vec3::new(0., 0., 2.),
            Vec3::new(5e-4, 0., 2.),
            Vec3::new(0., 5e-4, 2.),
        ]];
        let origin = Vec3::new(1e-4, 1e-4, 0.);
        assert!((obstructed_distance(&faces, origin, Vec3::Z, 10.) - 2.).abs() < 1e-6);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn bvh_empty_and_tiny_inputs() {
        let empty_default = TriangleBvh::default();
        assert!(empty_default.is_empty());
        assert_eq!(empty_default.triangle_count(), 0);
        assert_eq!(
            empty_default.obstructed_distance(Vec3::ZERO, Vec3::Z, 10.),
            10.
        );

        let empty_new = TriangleBvh::new(&[]);
        assert!(empty_new.is_empty());
        assert_eq!(empty_new.triangle_count(), 0);
        assert_eq!(empty_new.obstructed_distance(Vec3::ZERO, Vec3::Z, 10.), 10.);

        // Only degenerate and non-finite triangles: skipped at build time.
        let degenerate = [
            [Vec3::ZERO, Vec3::ZERO, Vec3::X],
            [Vec3::X, Vec3::Y, Vec3::X],
            [Vec3::NAN, Vec3::X, Vec3::Y],
            [Vec3::INFINITY, Vec3::X, Vec3::Y],
            [
                Vec3::new(0., 0., 1.),
                Vec3::new(f32::MAX, 0., 1.),
                Vec3::new(-f32::MAX, 0., 1.),
            ],
        ];
        let degen_bvh = TriangleBvh::new(&degenerate);
        assert!(degen_bvh.is_empty());
        assert_eq!(degen_bvh.triangle_count(), 0);
        assert_eq!(
            degen_bvh.obstructed_distance(Vec3::ZERO, Vec3::Z, 10.),
            obstructed_distance(&degenerate, Vec3::ZERO, Vec3::Z, 10.)
        );

        // 1 through 5 triangles (spanning the LEAF_CAP = 4 boundary).
        let stack: Vec<[Vec3; 3]> = (1..=5)
            .map(|k| {
                let z = (6 - k) as f32;
                [
                    Vec3::new(0., 0., z),
                    Vec3::new(2., 0., z),
                    Vec3::new(0., 2., z),
                ]
            })
            .collect();
        for n in 1..=5 {
            let slice = &stack[..n];
            let bvh = TriangleBvh::new(slice);
            assert!(!bvh.is_empty());
            assert_eq!(bvh.triangle_count(), n);
            let rays = [
                (Vec3::new(0.25, 0.25, 0.), Vec3::Z, 10.),
                (Vec3::new(0.25, 0.25, 10.), -Vec3::Z, 10.),
                (Vec3::new(0.25, 0.25, 0.), Vec3::Z, 0.5),
                (Vec3::new(0.25, 0.25, 0.), Vec3::Z, f32::INFINITY),
                (Vec3::new(0.25, 0.25, 0.), -Vec3::Z, 10.),
                (Vec3::new(5., 5., 0.), Vec3::Z, 10.),
                (Vec3::new(0.25, 0.25, 0.), Vec3::Z, 0.),
                (Vec3::new(0.25, 0.25, 0.), Vec3::Z, -5.),
                (Vec3::new(0.25, 0.25, 0.), Vec3::Z, f32::NEG_INFINITY),
                (Vec3::new(0.25, 0.25, 0.), Vec3::ZERO, 10.),
                (Vec3::NAN, Vec3::Z, 10.),
                (Vec3::new(0.25, 0.25, 0.), Vec3::INFINITY, 10.),
            ];
            for (origin, ray, max) in rays {
                let linear = obstructed_distance(slice, origin, ray, max);
                let accel = bvh.obstructed_distance(origin, ray, max);
                assert!(
                    (accel - linear).abs() <= 1e-6 || (accel == linear),
                    "n={n} origin={origin:?} ray={ray:?} max={max}: bvh={accel} linear={linear}"
                );
            }
            assert!(
                bvh.obstructed_distance(Vec3::new(0.25, 0.25, 0.), Vec3::Z, f32::NAN)
                    .is_nan()
            );
            assert!(
                obstructed_distance(slice, Vec3::new(0.25, 0.25, 0.), Vec3::Z, f32::NAN).is_nan()
            );
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn bvh_from_meshes_matches_linear() {
        let meshes: Vec<_> = [5.0, 2.0]
            .into_iter()
            .map(|z| CpuMesh {
                vertices: [[0., 0., z], [1., 0., z], [1., 1., z], [0., 1., z]]
                    .map(|position| Vertex {
                        uv1: [0.0; 2],
                        tangent: [0.0; 4],
                        lightmap_bounds: [0., 0., 1., 1.],
                        lightmap_uv: [0.; 2],
                        position,
                        normal: [0., 0., 1.],
                        uv: [0.; 2],
                        color: [1.; 4],
                    })
                    .into(),
                // Includes two trailing incomplete indices to confirm they are ignored.
                indices: vec![2, 0, 1, 2, 3, 0, 1, 2],
                material: 0,
                deformation: Default::default(),
            })
            .collect();
        let faces = triangles(&meshes);
        let bvh = TriangleBvh::from_meshes(&meshes);
        assert_eq!(bvh.triangle_count(), faces.len());
        for (x, y) in [(0.25, 0.75), (0.75, 0.25), (0.0, 0.5), (1.0, 0.5)] {
            for (origin, ray, max) in [
                (Vec3::new(x, y, 0.), Vec3::Z, 10.),
                (Vec3::new(x, y, 6.), -Vec3::Z, 10.),
                (Vec3::new(x, y, 0.), -Vec3::Z, 10.),
                (Vec3::new(x, y, 0.), Vec3::X, 10.),
                (Vec3::new(x, y, 0.), Vec3::Z, 1.),
            ] {
                let linear = obstructed_distance(&faces, origin, ray, max);
                let accel = bvh.obstructed_distance(origin, ray, max);
                assert!((accel - linear).abs() <= 1e-6);
            }
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn bvh_millimetre_and_sub_millimetre_triangles() {
        for leg in [5e-4_f32, 1e-7_f32] {
            let tri = [
                Vec3::new(0., 0., 2.),
                Vec3::new(leg, 0., 2.),
                Vec3::new(0., leg, 2.),
            ];
            let origin = Vec3::new(leg * 0.2, leg * 0.2, 0.);
            let linear = obstructed_distance(&[tri], origin, Vec3::Z, 10.);
            assert!((linear - 2.).abs() < 1e-6, "leg={leg} linear={linear}");
            let bvh = TriangleBvh::new(&[tri]);
            assert_eq!(bvh.triangle_count(), 1);
            let accel = bvh.obstructed_distance(origin, Vec3::Z, 10.);
            assert!((accel - 2.).abs() < 1e-6, "leg={leg} accel={accel}");
        }
    }

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_f32(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
        }

        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }

        fn unit_vec3(&mut self) -> Vec3 {
            loop {
                let v = Vec3::new(
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                );
                let len_sq = v.length_squared();
                if len_sq > 1e-4 && len_sq <= 1.0 {
                    return v / len_sq.sqrt();
                }
            }
        }
    }

    fn push_box(out: &mut Vec<[Vec3; 3]>, min: Vec3, max: Vec3) {
        let c = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        let faces = [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [2, 6, 7],
            [2, 7, 3],
            [0, 3, 7],
            [0, 7, 4],
            [1, 5, 6],
            [1, 6, 2],
        ];
        for [i, j, k] in faces {
            out.push([c[i], c[j], c[k]]);
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn bvh_differential_oracle_large_mixed_scene() {
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let mut tris: Vec<[Vec3; 3]> = Vec::with_capacity(2600);

        // 1. Axis-aligned boxes on exact grid planes so AABB faces align cleanly
        //    with axis-aligned test rays.
        let mut box_bounds: Vec<(Vec3, Vec3)> = Vec::new();
        for ix in -2..=2 {
            for iy in -2..=2 {
                for iz in -1..=1 {
                    let lo = Vec3::new(ix as f32 * 3.0, iy as f32 * 3.0, iz as f32 * 3.0);
                    let hi = lo + Vec3::splat(1.5);
                    push_box(&mut tris, lo, hi);
                    box_bounds.push((lo, hi));
                }
            }
        }

        // 2. 1,600 random triangles spanning varied scales and orientations.
        for i in 0..1600 {
            let center = Vec3::new(
                rng.range(-12.0, 12.0),
                rng.range(-12.0, 12.0),
                rng.range(-12.0, 12.0),
            );
            let scale = match i % 20 {
                0 => 5e-4,    // half-millimetre
                1 => 2e-5,    // sub-millimetre
                2..=4 => 8.0, // large
                _ => rng.range(0.1, 2.0),
            };
            let a = center + rng.unit_vec3() * scale;
            let b = center + rng.unit_vec3() * scale;
            let c = center + rng.unit_vec3() * scale;
            tris.push([a, b, c]);
        }

        // 3. Degenerate and non-finite triangles mixed in.
        let invalid_count = 12;
        for _ in 0..4 {
            let p = Vec3::new(
                rng.range(-5.0, 5.0),
                rng.range(-5.0, 5.0),
                rng.range(-5.0, 5.0),
            );
            tris.push([p, p, p + Vec3::X]);
            tris.push([Vec3::NAN, p, p + Vec3::Y]);
            tris.push([p, Vec3::INFINITY, p + Vec3::Z]);
        }
        // Collinear non-zero-edge triangles (kept in BVH, rejected in hit_triangle).
        for k in 0..8 {
            let p = Vec3::new(k as f32, 0.0, 0.0);
            tris.push([p, p + Vec3::X, p + Vec3::X * 2.0]);
        }

        // 4. Dedicated sub-millimetre targets at known coordinates.
        let micro_origin = Vec3::new(0.25e-4, 0.25e-4, -4.0);
        tris.push([
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1e-4, 0.0, 0.0),
            Vec3::new(0.0, 1e-4, 0.0),
        ]);

        assert!(tris.len() >= 2500);
        let bvh = TriangleBvh::new(&tris);
        assert_eq!(bvh.triangle_count(), tris.len() - invalid_count);

        let mut hit_rays = 0usize;
        let mut check_ray = |origin: Vec3, ray: Vec3, max: f32| {
            let linear = obstructed_distance(&tris, origin, ray, max);
            let accel = bvh.obstructed_distance(origin, ray, max);
            assert!(
                accel == linear || (accel - linear).abs() <= 1e-6,
                "origin={origin:?} ray={ray:?} max={max}: bvh={accel} linear={linear}"
            );
            if linear < max {
                hit_rays += 1;
            }
        };

        // Hit the embedded sub-millimetre triangle.
        check_ray(micro_origin, Vec3::Z, 10.0);

        // 800 general deterministic rays across varied origins, directions, and max bounds.
        for i in 0..800 {
            let origin = Vec3::new(
                rng.range(-15.0, 15.0),
                rng.range(-15.0, 15.0),
                rng.range(-15.0, 15.0),
            );
            let ray = rng.unit_vec3();
            let max = match i % 10 {
                0 => 2.5,
                1 => f32::INFINITY,
                _ => 40.0,
            };
            check_ray(origin, ray, max);
        }

        // 450 axis-aligned rays with origins lying directly on box AABB faces
        // and shared planes (testing ray[axis] == 0.0 with origin == bmin/bmax).
        let axes = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
        for (i, &(lo, hi)) in box_bounds.iter().enumerate() {
            let mid = (lo + hi) * 0.5;
            for (a_idx, &dir) in axes.iter().enumerate() {
                // Place the two perpendicular coordinates directly on AABB min/max faces
                // or face midpoints, and start before the box along the ray axis.
                let face_pick = (i + a_idx) % 3;
                let mut origin = match face_pick {
                    0 => lo,
                    1 => hi,
                    _ => Vec3::new(lo.x, hi.y, mid.z),
                };
                if dir.x != 0.0 {
                    origin.x = -dir.x * 20.0;
                } else if dir.y != 0.0 {
                    origin.y = -dir.y * 20.0;
                } else {
                    origin.z = -dir.z * 20.0;
                }
                check_ray(origin, dir, 50.0);
            }
        }

        assert!(
            hit_rays > 200,
            "expected substantial hit coverage, got {hit_rays}"
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn bvh_deep_unbalanced_and_coincident_clusters() {
        let mut tris = Vec::with_capacity(320);
        // 256 identical triangles (zero centroid extent -> median fallback).
        let same = [
            Vec3::new(0.0, 0.0, 3.0),
            Vec3::new(2.0, 0.0, 3.0),
            Vec3::new(0.0, 2.0, 3.0),
        ];
        tris.resize(256, same);
        // 64 exponentially spaced triangles pushing SAH deep before median fallback.
        for k in 0..64 {
            let x = 2.0_f32.powi(-k);
            let s = x * 0.25 + 1e-4;
            tris.push([
                Vec3::new(x, 0.0, 5.0 + k as f32 * 0.01),
                Vec3::new(x + s, 0.0, 5.0 + k as f32 * 0.01),
                Vec3::new(x, s, 5.0 + k as f32 * 0.01),
            ]);
        }
        let bvh = TriangleBvh::new(&tris);
        assert_eq!(bvh.triangle_count(), tris.len());
        for (origin, ray, max) in [
            (Vec3::new(0.25, 0.25, 0.0), Vec3::Z, 10.0),
            (Vec3::new(0.25, 0.25, 10.0), -Vec3::Z, 10.0),
            (Vec3::new(1.0 + 0.05, 0.05, 0.0), Vec3::Z, 10.0),
            (Vec3::new(0.001, 0.0001, 0.0), Vec3::Z, 10.0),
            (Vec3::new(-5.0, -5.0, 0.0), Vec3::Z, 10.0),
        ] {
            let linear = obstructed_distance(&tris, origin, ray, max);
            let accel = bvh.obstructed_distance(origin, ray, max);
            assert!((accel - linear).abs() <= 1e-6);
        }
    }
}
