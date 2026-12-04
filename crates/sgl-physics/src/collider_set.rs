//! A world the crate stores: colliders bucketed into a uniform grid.

use std::collections::HashMap;

use crate::cell_world::{cell_index, step_box, step_count};
use crate::query::pad;
use crate::shape::Collider;
use crate::space::{self, CellRange, Vector};
use crate::world::{Unanswered, World};

/// Most grid cells one collider is bucketed into. A collider spanning more
/// (a long floor at a small cell size) is kept apart and offered to every
/// query whose cells it meets, so an insert never walks an unbounded cell
/// range.
const MAX_COLLIDER_CELLS: u64 = 1024;

/// How many colliders a scan tests in the time a query asks one grid cell
/// for its bucket, so a query asks its cells only while they number at most
/// an eighth of the colliders, and scans the colliders otherwise. Measured
/// between 5 and 30 (D-111): a cell costs a hash lookup whether or not it
/// holds anything, a scanned collider one comparison of two cell ranges.
const CELL_COST: u64 = 8;

/// Colliders bucketed into a uniform grid, for worlds of many colliders.
///
/// The grid's cell size is the game's choice: it is a spatial hash bucket,
/// not a tile size. Cells near the typical collider size keep queries small;
/// larger cells offer more candidates, smaller ones bucket each collider in
/// more cells. Either way a query only narrows the candidates: the crate
/// tests each one exactly.
///
/// A set is derived data. A game may keep one and update it as its
/// colliders move, or rebuild it from its own state at any step, in any
/// order, and get the same results: no result depends on the order
/// colliders were inserted, moved or removed in.
///
/// Ids are unique within a set, and the game's id is how it updates one:
/// [`insert`](Self::insert) adds a collider or replaces the one with its id,
/// [`set_position`](Self::set_position) and
/// [`set_velocity`](Self::set_velocity) move it, and
/// [`remove`](Self::remove) takes it out. SGL hands out no handle, so an id
/// that carries a generation never aliases an old collider.
///
/// A moving query ([`cast`](crate::cast), [`ray`](crate::ray),
/// [`slide`](crate::slide()) and the rest) walks only the cells along its
/// motion, as a [`CellWorld`](crate::CellWorld) does, so a long ray or sweep
/// across a large set is offered what lies along it, not everything in the
/// box enclosing it. A query offers each collider once and allocates
/// nothing.
///
/// Work is bounded whatever the boxes' size: a collider spanning more than
/// 1024 cells is not bucketed but checked by every query whose cells it
/// meets, and a query whose region, or whose walk along a motion, spans more
/// cells than an eighth of the colliders the set holds scans the colliders
/// instead, against the box enclosing the region or the motion. A query
/// asks at most that many cells, or tests each collider once. An inverted
/// or non-finite box addresses no cells and is never a candidate.
///
/// Each collider is bucketed by its box grown by its own rounding allowance
/// (see [`World`]), so one whose face a body reaches exactly is offered even
/// when the face, computed relative to the body, lies a rounding step from
/// the cell boundary it sits on.
#[derive(Debug, Clone)]
pub struct ColliderSet<V: Vector> {
    cell_size: f32,
    colliders: Vec<Collider<V>>,
    /// The cells each collider meets, kept so a scan need not recompute them.
    ranges: Vec<Option<CellRange<V>>>,
    /// Grid cell -> positions in `colliders` of those meeting it.
    grid: HashMap<V::Cell, Vec<usize>>,
    /// Colliders spanning more than [`MAX_COLLIDER_CELLS`] cells.
    oversized: Vec<usize>,
    /// Id -> position in `colliders`. Only looked up, never iterated, so it
    /// never reaches a result.
    slots: HashMap<u64, usize>,
}

impl<V: Vector> ColliderSet<V> {
    /// An empty set bucketed at `cell_size` world units per grid cell.
    ///
    /// # Panics
    /// If `cell_size` is not positive and finite: an authoring error. A zero,
    /// negative or non-finite size cannot address a grid.
    #[must_use]
    pub fn new(cell_size: f32) -> Self {
        assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "ColliderSet: cell size must be positive and finite, got {cell_size}"
        );
        Self {
            cell_size,
            colliders: Vec::new(),
            ranges: Vec::new(),
            grid: HashMap::new(),
            oversized: Vec::new(),
            slots: HashMap::new(),
        }
    }

    /// World units per broadphase grid cell.
    #[must_use]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Adds a collider, bucketing it into every grid cell its enclosing box,
    /// grown by its rounding allowance, meets, or keeping it apart when that
    /// is more than 1024 cells. A collider whose id is already in the set
    /// replaces that one. Returns whether the id was already present.
    pub fn insert(&mut self, collider: Collider<V>) -> bool {
        let (index, present) = if let Some(&index) = self.slots.get(&collider.id) {
            self.unbucket(index);
            self.colliders[index] = collider;
            (index, true)
        } else {
            let index = self.colliders.len();
            self.slots.insert(collider.id, index);
            self.colliders.push(collider);
            self.ranges.push(None);
            (index, false)
        };
        self.bucket(index);
        present
    }

    /// Moves the collider with `id` to `position`, rebucketing it when it
    /// then meets other grid cells: a move within the cells it already meets
    /// touches no bucket. Returns whether the id was present; an absent id
    /// changes nothing.
    pub fn set_position(&mut self, id: u64, position: V) -> bool {
        let Some(&index) = self.slots.get(&id) else {
            return false;
        };
        let moved = Collider {
            position,
            ..self.colliders[index]
        };
        let range = self.cells_of(&moved);
        if range != self.ranges[index] {
            self.unbucket(index);
            self.place(index, range);
        }
        self.colliders[index] = moved;
        true
    }

    /// Sets the velocity of the collider with `id`, in world units per
    /// second. Returns whether the id was present; an absent id changes
    /// nothing.
    pub fn set_velocity(&mut self, id: u64, velocity: V) -> bool {
        let Some(&index) = self.slots.get(&id) else {
            return false;
        };
        self.colliders[index].velocity = velocity;
        true
    }

    /// Takes the collider with `id` out of the set. Returns whether the id
    /// was present.
    pub fn remove(&mut self, id: u64) -> bool {
        let Some(index) = self.slots.remove(&id) else {
            return false;
        };
        self.unbucket(index);
        let last = self.colliders.len() - 1;
        if index != last {
            // The last collider takes the hole: its buckets and slot name
            // its new place.
            self.unbucket(last);
            self.colliders.swap(index, last);
            self.slots.insert(self.colliders[index].id, index);
        }
        self.colliders.pop();
        self.ranges.pop();
        if index != last {
            self.bucket(index);
        }
        true
    }

    /// The grid cells `collider`'s enclosing box, grown by its rounding
    /// allowance, meets, or `None` when the box is inverted or not finite.
    fn cells_of(&self, collider: &Collider<V>) -> Option<CellRange<V>> {
        let grown = collider.shape.half_extents() + collider.rounding();
        CellRange::<V>::of_corners(
            collider.position - grown,
            collider.position + grown,
            self.cell_size,
        )
    }

    /// Buckets the collider at `index` into every grid cell it meets
    /// ([`Self::cells_of`]), or keeps it apart when that is more than
    /// [`MAX_COLLIDER_CELLS`] cells.
    fn bucket(&mut self, index: usize) {
        self.place(index, self.cells_of(&self.colliders[index]));
    }

    /// Buckets the collider at `index`, which is in no bucket, as meeting
    /// the cells `range`.
    fn place(&mut self, index: usize, range: Option<CellRange<V>>) {
        if let Some(cells) = range {
            if cells.count() > MAX_COLLIDER_CELLS {
                self.oversized.push(index);
            } else {
                cells.for_each(|cell| self.grid.entry(cell).or_default().push(index));
            }
        }
        self.ranges[index] = range;
    }

    /// Takes the collider at `index` out of the grid, leaving its slot.
    fn unbucket(&mut self, index: usize) {
        let Some(cells) = self.ranges[index].take() else {
            return;
        };
        if cells.count() > MAX_COLLIDER_CELLS {
            self.oversized.retain(|&other| other != index);
            return;
        }
        cells.for_each(|cell| {
            if let Some(bucket) = self.grid.get_mut(&cell) {
                bucket.retain(|&other| other != index);
                if bucket.is_empty() {
                    self.grid.remove(&cell);
                }
            }
        });
    }

    /// Number of colliders in the set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.colliders.len()
    }

    /// Whether the set holds no colliders.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty()
    }

    /// Removes every collider and its grid buckets, keeping the cell size.
    pub fn clear(&mut self) {
        self.colliders.clear();
        self.ranges.clear();
        self.grid.clear();
        self.oversized.clear();
        self.slots.clear();
    }

    /// The colliders, in the set's own order, which inserts and removals
    /// change. No query result depends on it.
    pub fn iter(&self) -> std::slice::Iter<'_, Collider<V>> {
        self.colliders.iter()
    }

    /// Whether a query of `cells` grid cells scans the colliders instead of
    /// asking the cells: when the cells would cost more ([`CELL_COST`]).
    fn scans(&self, cells: u64) -> bool {
        cells.saturating_mul(CELL_COST) > self.colliders.len() as u64
    }

    /// Offers every collider whose cells meet `cells`, each once, by asking
    /// the cells, or by scanning the colliders when that is cheaper
    /// ([`Self::scans`]).
    fn offer_near(&self, cells: &CellRange<V>, visit: &mut dyn FnMut(&Collider<V>)) {
        if self.scans(cells.count()) {
            for (collider, range) in self.colliders.iter().zip(&self.ranges) {
                if range.is_some_and(|range| range.meets(cells)) {
                    visit(collider);
                }
            }
            return;
        }
        self.offer_cells(cells, None, visit);
        self.offer_oversized(cells, visit);
    }

    /// Offers every bucketed collider that meets `cells` and not `before`,
    /// each once, asking only the cells of `cells` outside `before`.
    ///
    /// A collider is in the bucket of every cell it meets, so it is offered
    /// from one of them only: the lowest cell along every axis that it
    /// shares with `cells`. No list of those already offered is kept.
    fn offer_cells(
        &self,
        cells: &CellRange<V>,
        before: Option<&CellRange<V>>,
        visit: &mut dyn FnMut(&Collider<V>),
    ) {
        cells.for_each(|cell| {
            if before.is_some_and(|before| before.contains(cell)) {
                return;
            }
            let Some(bucket) = self.grid.get(&cell) else {
                return;
            };
            for &index in bucket {
                let Some(range) = &self.ranges[index] else {
                    continue;
                };
                if before.is_none_or(|before| !before.meets(range))
                    && cells.first_shared(range) == cell
                {
                    visit(&self.colliders[index]);
                }
            }
        });
    }

    /// Offers every collider kept apart from the grid whose cells meet
    /// `cells`, each once.
    fn offer_oversized(&self, cells: &CellRange<V>, visit: &mut dyn FnMut(&Collider<V>)) {
        for &index in &self.oversized {
            if self.ranges[index].is_some_and(|range| range.meets(cells)) {
                visit(&self.colliders[index]);
            }
        }
    }

    /// The walk along `motion`, when asking its cells is cheaper than
    /// scanning ([`Self::scans`]): how many equal steps the motion is cut
    /// into, each crossing at most one cell along every axis, and the cells
    /// the box `min..=max` sweeps through step `i`. `None` when the motion
    /// stays within a cell or the walk asks too many cells: the box
    /// `lo..=hi` enclosing the sweep then answers.
    ///
    /// Each step's box is grown by the rounding of the sweep's largest
    /// coordinate, which covers the rounding of the steps' ends, and held
    /// to the box `lo..=hi` enclosing the whole sweep, so the walk asks no
    /// cell outside the sweep's own. Along each axis a step's cells never
    /// lie behind those of the step before, so a collider that meets two
    /// steps meets every step between them.
    fn walk(
        &self,
        (min, max): (V, V),
        motion: V,
        (lo, hi): (V, V),
    ) -> Option<(i32, impl Fn(i32) -> Option<CellRange<V>>)> {
        // An inverted box, or a motion that is not finite, is nothing to
        // step: the enclosing cells answer it.
        if (0..V::AXES).any(|axis| min[axis] > max[axis]) || !space::is_finite(motion) {
            return None;
        }
        // A finite motion's count is a number, infinite at most. One past
        // `i32` saturates, and a walk of even that many steps scans: no set
        // holds eight colliders for each.
        let steps = step_count(motion, self.cell_size);
        if steps <= 1.0 {
            return None;
        }
        let steps = cell_index(steps);
        if self.scans(u64::from(steps.unsigned_abs())) {
            return None;
        }
        let grow = pad(lo, hi);
        let cell_size = self.cell_size;
        let step = move |i: i32| {
            let (from, to) = step_box(min, max, motion, i, steps);
            CellRange::<V>::of_corners(
                space::max_each(from - grow, lo),
                space::min_each(to + grow, hi),
                cell_size,
            )
        };
        let mut walked = 0u64;
        let mut before: Option<CellRange<V>> = None;
        for i in 0..steps {
            let range = step(i);
            if let Some(range) = range {
                let seen = before.map_or(0, |before| range.shared(&before));
                walked = walked.saturating_add(range.count() - seen);
                if self.scans(walked) {
                    return None;
                }
            }
            before = range;
        }
        Some((steps, step))
    }
}

impl<V: Vector> World<V> for ColliderSet<V> {
    fn colliders_near(
        &self,
        min: V,
        max: V,
        visit: &mut dyn FnMut(&Collider<V>),
    ) -> Result<(), Unanswered> {
        if let Some(cells) = CellRange::<V>::of_corners(min, max, self.cell_size) {
            self.offer_near(&cells, visit);
        }
        Ok(())
    }

    /// Walks the cells along the motion, as
    /// [`CellWorld`](crate::CellWorld) does: the motion is cut into as many
    /// equal steps as it crosses cells along its longest axis, and each
    /// step asks the cells its swept box meets that the step before did
    /// not. A motion within one cell, or a walk of more cells than an
    /// eighth of the set's colliders, is answered from the box enclosing
    /// the start and the end.
    fn colliders_along(
        &self,
        min: V,
        max: V,
        motion: V,
        visit: &mut dyn FnMut(&Collider<V>),
    ) -> Result<(), Unanswered> {
        let (lo, hi) = (
            space::min_each(min, min + motion),
            space::max_each(max, max + motion),
        );
        let Some(cells) = CellRange::<V>::of_corners(lo, hi, self.cell_size) else {
            return Ok(());
        };
        let Some((steps, step)) = self.walk((min, max), motion, (lo, hi)) else {
            self.offer_near(&cells, visit);
            return Ok(());
        };
        let mut before: Option<CellRange<V>> = None;
        for i in 0..steps {
            let range = step(i);
            if let Some(range) = &range {
                self.offer_cells(range, before.as_ref(), visit);
            }
            before = range;
        }
        self.offer_oversized(&cells, visit);
        Ok(())
    }
}

impl<'a, V: Vector> IntoIterator for &'a ColliderSet<V> {
    type Item = &'a Collider<V>;
    type IntoIter = std::slice::Iter<'a, Collider<V>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{ColliderKind, Shape};
    use crate::{ALL_LAYERS, cast, ray_spans};
    use sgl_core::math::{Vec2, Vec3};
    use wasm_bindgen_test::wasm_bindgen_test;

    fn boxed(id: u64, cx: f32, cy: f32, hx: f32, hy: f32) -> Collider<Vec2> {
        Collider::new(
            id,
            Shape::Box {
                half: Vec2::new(hx, hy),
            },
            Vec2::new(cx, cy),
        )
    }

    fn region(cx: f32, cy: f32, hx: f32, hy: f32) -> (Vec2, Vec2) {
        let (c, h) = (Vec2::new(cx, cy), Vec2::new(hx, hy));
        (c - h, c + h)
    }

    /// Ids at or above this belong to a [`crowded`] set's filler.
    const CROWD: u64 = 1 << 32;

    /// `set` with 4096 more colliders, 5000 units and more down and left
    /// of the origin, so a query of up to 512 cells asks its cells where
    /// the same query of `set` alone scans its few colliders.
    fn crowded(set: &ColliderSet<Vec2>) -> ColliderSet<Vec2> {
        let mut crowd = set.clone();
        for i in 0..4096u16 {
            let x = -5000.0 - f32::from(i % 64) * 8.0;
            let y = -5000.0 - f32::from(i / 64) * 8.0;
            crowd.insert(boxed(CROWD + u64::from(i), x, y, 0.5, 0.5));
        }
        crowd
    }

    /// The ids `set` offers for a region, ascending, repeats kept.
    fn offered<V: Vector>(set: &ColliderSet<V>, min: V, max: V) -> Vec<u64> {
        let mut ids = Vec::new();
        set.colliders_near(min, max, &mut |c| ids.push(c.id))
            .unwrap();
        ids.sort_unstable();
        ids
    }

    /// The ids `set` offers along a motion, ascending, repeats kept.
    fn offered_along<V: Vector>(set: &ColliderSet<V>, min: V, max: V, motion: V) -> Vec<u64> {
        let mut ids = Vec::new();
        set.colliders_along(min, max, motion, &mut |c| ids.push(c.id))
            .unwrap();
        ids.sort_unstable();
        ids
    }

    /// The ids offered for a region, which must be the same whether the
    /// set answers by scanning its few colliders or, [`crowded`], by asking
    /// its cells.
    fn query(set: &ColliderSet<Vec2>, (min, max): (Vec2, Vec2)) -> Vec<u64> {
        let scanned = offered(set, min, max);
        let mut asked = offered(&crowded(set), min, max);
        asked.retain(|&id| id < CROWD);
        assert_eq!(asked, scanned, "cells and scan disagree");
        scanned
    }

    /// A vector of the first `V::AXES` of three components.
    fn vector<V: Vector>(components: [f32; 3]) -> V {
        let mut v = V::ZERO;
        for axis in 0..V::AXES {
            v[axis] = components[axis];
        }
        v
    }

    /// Seeded numbers (xorshift64), so every run tests the same scenes.
    struct Seeded(u64);

    impl Seeded {
        /// The next number in `0..below`.
        fn below(&mut self, below: u16) -> u16 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            u16::try_from((self.0 >> 40) % u64::from(below)).unwrap()
        }

        /// A multiple of a quarter in `-quarters / 4..=quarters / 4`:
        /// coordinates that land on cell boundaries and on each other's
        /// faces exactly.
        fn quarters(&mut self, quarters: u16) -> f32 {
            (f32::from(self.below(2 * quarters + 1)) - f32::from(quarters)) * 0.25
        }

        /// A vector of [`Self::quarters`].
        fn vector<V: Vector>(&mut self, quarters: u16) -> V {
            let components = [0; 3].map(|_: u8| self.quarters(quarters));
            vector(components)
        }
    }

    /// Whether the closed box `min..=max` moved by `motion` ever meets the
    /// closed box `lo..=hi` grown by `grow`: the slab test, in `f64`, where
    /// the `f32` inputs and their differences are exact.
    fn sweep_meets<V: Vector>(sweep: (V, V, V), target: (V, V), grow: f64) -> bool {
        let (min, max, motion) = sweep;
        let (mut enter, mut leave) = (0.0f64, 1.0f64);
        for axis in 0..V::AXES {
            let (lo, hi) = (
                f64::from(target.0[axis]) - grow,
                f64::from(target.1[axis]) + grow,
            );
            let (min, max, d) = (
                f64::from(min[axis]),
                f64::from(max[axis]),
                f64::from(motion[axis]),
            );
            if d == 0.0 {
                if max < lo || min > hi {
                    return false;
                }
                continue;
            }
            let (a, b) = ((lo - max) / d, (hi - min) / d);
            enter = enter.max(a.min(b));
            leave = leave.min(a.max(b));
        }
        enter <= leave
    }

    /// The box a collider occupies.
    fn box_of<V: Vector>(collider: &Collider<V>) -> (V, V) {
        let half = collider.shape.half_extents();
        (collider.position - half, collider.position + half)
    }

    /// #249: colliders at negative, fractional coordinates with a cell size
    /// that does not divide them are found by a query in their cells, and a
    /// non-finite region finds nothing even with a collider at the origin.
    #[wasm_bindgen_test(unsupported = test)]
    fn negative_fractional_boxes_are_found_and_non_finite_regions_find_nothing() {
        let mut set = ColliderSet::new(1.5);
        set.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        set.insert(boxed(1, -2.2, -3.7, 0.4, 0.4));
        assert_eq!(query(&set, region(-2.5, -4.0, 0.2, 0.2)), vec![1]);
        assert_eq!(query(&set, region(-5.0, -5.0, 0.2, 0.2)), Vec::<u64>::new());
        assert_eq!(query(&set, region(0.2, 0.2, 0.1, 0.1)), vec![0]);
        assert!(query(&set, region(f32::NAN, 0.0, 1.0, 1.0)).is_empty());
        assert!(query(&set, region(0.0, 0.0, f32::INFINITY, 1.0)).is_empty());
    }

    /// The configured cell size must drive bucketing. With cells far larger
    /// than the colliders, two boxes 50 units apart share a cell and both come
    /// back as candidates; a hard-coded cell size would return only the near
    /// one.
    #[wasm_bindgen_test(unsupported = test)]
    fn configured_cell_size_decides_bucketing() {
        let mut coarse = ColliderSet::new(100.0);
        coarse.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        coarse.insert(boxed(1, 50.0, 0.0, 0.5, 0.5));
        assert_eq!(query(&coarse, region(0.0, 0.0, 1.0, 1.0)), vec![0, 1]);

        let mut fine = ColliderSet::new(1.0);
        fine.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        fine.insert(boxed(1, 50.0, 0.0, 0.5, 0.5));
        assert_eq!(query(&fine, region(0.0, 0.0, 1.0, 1.0)), vec![0]);
    }

    /// A collider wider than one cell must be reachable from every cell it
    /// covers and still be offered exactly once. At a 0.25 cell size the
    /// wide floor occupies dozens of buckets, so offering it from each
    /// repeats it and centre-only bucketing loses it.
    #[wasm_bindgen_test(unsupported = test)]
    fn multi_cell_colliders_are_candidates_once() {
        let mut set = ColliderSet::new(0.25);
        set.insert(boxed(0, 0.0, 0.0, 1.0, 0.25));
        set.insert(boxed(1, 10.0, 10.0, 0.5, 0.5));
        set.insert(boxed(2, 0.5, 0.5, 0.3, 0.3));

        assert_eq!(query(&set, region(0.0, 0.0, 1.0, 1.0)), vec![0, 2]);
        // Reachable from a region touching only its right end.
        assert_eq!(query(&set, region(0.9, -0.2, 0.05, 0.02)), vec![0]);
        assert_eq!(query(&set, region(10.0, 10.0, 0.1, 0.1)), vec![1]);
    }

    /// Clearing must drop the grid too. Colliders alone would leave buckets
    /// holding positions that no longer exist, and the next query would read
    /// past the end of the set.
    #[wasm_bindgen_test(unsupported = test)]
    fn clear_drops_the_grid_with_the_colliders() {
        let mut set = crowded(&ColliderSet::new(1.0));
        set.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        set.insert(boxed(1, 1.0, 0.0, 0.5, 0.5));
        set.clear();

        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert!(query(&set, region(0.0, 0.0, 2.0, 2.0)).is_empty());

        set.insert(boxed(7, 0.0, 0.0, 0.5, 0.5).with_kind(ColliderKind::Sensor));
        assert_eq!(query(&set, region(0.0, 0.0, 0.5, 0.5)), vec![7]);
        assert_eq!(
            set.iter().next().map(|c| (c.id, c.kind)),
            Some((7, ColliderKind::Sensor))
        );
    }

    /// #316: a query region spanning 4e12 cells returns the colliders in it
    /// without walking its cells.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_huge_query_region_is_answered_without_walking_its_cells() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        set.insert(boxed(1, 9e5, -9e5, 0.5, 0.5));
        set.insert(boxed(2, 3e6, 0.0, 0.5, 0.5));
        assert_eq!(query(&set, region(0.0, 0.0, 1e6, 1e6)), vec![0, 1]);
    }

    /// #316: an inverted box (negative half-extents spanning cells) addresses
    /// no cells: as a collider it is never a candidate, and as a region it
    /// finds nothing, whether the query asks the grid or scans.
    #[wasm_bindgen_test(unsupported = test)]
    fn inverted_boxes_address_no_cells() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        set.insert(boxed(1, 0.0, 0.0, -3.0, -3.0));
        for i in 0..8u8 {
            set.insert(boxed(2 + u64::from(i), -50.0, f32::from(i) * 4.0, 0.5, 0.5));
        }
        assert_eq!(query(&set, region(0.0, 0.0, 0.5, 0.5)), vec![0]);
        assert_eq!(query(&set, region(0.0, 0.0, 500.0, 500.0)).len(), 9);
        assert!(query(&set, region(0.0, 0.0, -2.0, -2.0)).is_empty());
        assert!(query(&set, region(0.0, 0.0, -500.0, -500.0)).is_empty());
    }

    /// #316: a collider spanning 4e12 cells is inserted without walking its
    /// cells and is still found by a query from inside it, and only there.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_huge_collider_is_found_from_the_cells_it_covers() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(0, 3e6, 0.0, 0.5, 0.5));
        set.insert(boxed(1, 0.0, 0.0, 1e6, 1e6));
        assert_eq!(query(&set, region(5e5, -5e5, 0.5, 0.5)), vec![1]);
        assert_eq!(query(&set, region(3e6, 0.0, 0.5, 0.5)), vec![0]);
        set.clear();
        assert!(query(&set, region(5e5, -5e5, 0.5, 0.5)).is_empty());
    }

    /// A non-finite box must address no cells. Saturating casts would otherwise
    /// turn an infinite bound into a walk over four billion grid cells.
    #[wasm_bindgen_test(unsupported = test)]
    fn non_finite_regions_address_no_cells() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        assert!(
            query(&set, region(0.0, 0.0, f32::INFINITY, 1.0)).is_empty(),
            "an infinite region must not be walked cell by cell"
        );
        assert!(query(&set, region(f32::NAN, 0.0, 1.0, 1.0)).is_empty());
    }

    /// The grid works in three dimensions: a box is found from a region on
    /// its z extent and not from one beside it on z alone.
    #[wasm_bindgen_test(unsupported = test)]
    fn three_dimensional_boxes_are_bucketed_along_z() {
        let mut set = ColliderSet::new(1.0);
        set.insert(Collider::new(
            0,
            Shape::Box {
                half: Vec3::splat(0.5),
            },
            Vec3::new(0.0, 0.0, 5.0),
        ));
        // Enough colliders elsewhere that the query asks its cells.
        for i in 0..256u16 {
            set.insert(Collider::new(
                1 + u64::from(i),
                Shape::Box {
                    half: Vec3::splat(0.5),
                },
                Vec3::new(100.0 + f32::from(i) * 2.0, 0.0, 0.0),
            ));
        }
        let at = |z: f32| {
            offered(
                &set,
                Vec3::new(-0.2, -0.2, z - 0.2),
                Vec3::new(0.2, 0.2, z + 0.2),
            )
        };
        assert_eq!(at(5.0), vec![0]);
        assert!(at(0.0).is_empty());
    }

    /// An id is unique within a set: inserting id 1 again replaces it, so
    /// the old wall (x 2..3) no longer blocks a body moving right and the
    /// new one (x 5..6) does, and the set holds one collider.
    #[wasm_bindgen_test(unsupported = test)]
    fn inserting_an_id_again_replaces_the_collider() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(1, 2.5, 0.0, 0.5, 2.0));
        set.insert(boxed(1, 5.5, 0.0, 0.5, 2.0));
        assert_eq!(set.len(), 1);
        let body = Shape::Box {
            half: Vec2::splat(0.5),
        };
        let hit = crate::cast(&body, Vec2::ZERO, Vec2::new(10.0, 0.0), &set, u32::MAX)
            .unwrap()
            .expect("the new wall blocks");
        // The body's right edge reaches x = 5 after 4.5 of 10 units.
        assert_eq!((hit.t, hit.id), (0.45, 1));
    }

    /// Defect (#992): a move that leaves a collider in the cells it already
    /// meets took it out of every bucket and put it back. Oracle: the
    /// buckets themselves. Two boxes share cell (0, 0), the first inserted
    /// listed first; taking the first out and putting it back would list it
    /// last. The move still moves it, as a ray that meets its face at the
    /// new place shows, and a move to other cells is found there and no
    /// longer where it was.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_move_within_its_cells_touches_no_bucket() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(1, 0.5, 0.5, 0.125, 0.125));
        set.insert(boxed(2, 0.5, 0.5, 0.25, 0.25));
        let buckets = set.grid.clone();

        assert!(set.set_position(1, Vec2::new(0.75, 0.25)));
        assert_eq!(set.grid, buckets, "a bucket was rewritten");
        // Box 1 now spans x 0.625..0.875 and y 0.125..0.375. A ray from
        // x = -1.375 along +x at y = 0.1875 passes under box 2 (y from
        // 0.25) and meets box 1's left face after 2 of its 4 units; where
        // box 1 was (x from 0.375, y from 0.375) it would meet nothing.
        let from = Vec2::new(-1.375, 0.1875);
        let hit = crate::ray(from, Vec2::new(4.0, 0.0), &set, ALL_LAYERS)
            .unwrap()
            .expect("box 1 is in the way");
        assert_eq!((hit.t, hit.id), (0.5, 1));

        assert!(set.set_position(1, Vec2::new(5.5, 0.5)));
        assert_ne!(set.grid, buckets);
        assert_eq!(query(&set, region(5.5, 0.5, 0.1, 0.1)), vec![1]);
        assert_eq!(query(&set, region(0.5, 0.5, 0.1, 0.1)), vec![2]);
        assert!(!set.set_position(9, Vec2::ZERO));
        assert_eq!(set.len(), 2);
    }

    /// Defect: a set kept and moved by id that drifts from the colliders it
    /// holds: a move skipped because its cells looked the same, a bucket
    /// left behind, a collider lost on its way into or out of the oversized
    /// list or a place that is not finite. Oracle: a set rebuilt from the
    /// colliders' final places. After 2000 seeded moves of 40 colliders
    /// (jitters within a cell, jumps across cells, one long floor that is
    /// oversized at this cell size, and places that are not finite and back)
    /// the kept set holds the same colliders and offers the same ids for 200
    /// regions, both when it scans its 40 colliders and, [`crowded`], when
    /// it asks its cells.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_set_moved_by_id_offers_what_a_rebuilt_one_does() {
        let mut seeded = Seeded(0x0992_5e7b_0c5e_11d5);
        let mut kept = ColliderSet::new(0.75);
        let mut places = Vec::new();
        for id in 0..40u64 {
            // Collider 0 is a floor 60 across and 12 deep: 1360 cells.
            let half = if id == 0 {
                Vec2::new(30.0, 6.0)
            } else {
                Vec2::new(0.3, 0.2)
            };
            let collider = Collider::new(id, Shape::Box { half }, seeded.vector(40));
            kept.insert(collider);
            places.push(collider);
        }
        let mut kept_crowded = crowded(&kept);
        for _ in 0..2000 {
            let which = usize::from(seeded.below(40));
            let at = places[which].position;
            let to = match seeded.below(8) {
                0 => seeded.vector(40),
                1 => Vec2::new(f32::NAN, at.y),
                2 => Vec2::new(at.x, f32::INFINITY),
                _ if at.is_finite() => at + seeded.vector::<Vec2>(1) * 0.125,
                _ => seeded.vector(40),
            };
            places[which].position = to;
            assert!(kept.set_position(places[which].id, to));
            assert!(kept_crowded.set_position(places[which].id, to));
        }
        let mut rebuilt = ColliderSet::new(0.75);
        for collider in &places {
            rebuilt.insert(*collider);
        }
        let rebuilt_crowded = crowded(&rebuilt);
        let bits = |c: &Collider<Vec2>| (c.id, c.position.x.to_bits(), c.position.y.to_bits());
        let mut held: Vec<_> = kept.iter().map(bits).collect();
        held.sort_unstable();
        assert_eq!(held, places.iter().map(bits).collect::<Vec<_>>());
        let mut found = 0;
        for _ in 0..200 {
            let centre: Vec2 = seeded.vector(48);
            let half = Vec2::splat(f32::from(seeded.below(12)) * 0.25);
            let (min, max) = (centre - half, centre + half);
            let expected = offered(&rebuilt, min, max);
            assert_eq!(offered(&kept, min, max), expected, "{min:?} {max:?}");
            assert_eq!(offered(&rebuilt_crowded, min, max), expected);
            assert_eq!(offered(&kept_crowded, min, max), expected);
            found += expected.len();
        }
        // The regions were not all empty.
        assert!(found > 200, "{found}");
    }

    /// Defect (#992): a ray across a set offered every collider in the box
    /// enclosing it. Oracle: the walk the contract states, by hand. A ray
    /// from (0.5, 0.5) by (60, 60) over unit cells crosses 60 cells along
    /// each axis, so it is cut into 60 steps of one cell, and step `k`'s
    /// swept box, from (k + 0.5) to (k + 1.5) on both axes, meets the four
    /// cells `{k, k + 1}²`. With a box in every cell of a 64 x 64 lattice,
    /// that is the boxes whose two cell coordinates differ by at most one,
    /// from 0 to 60: 61 + 60 + 60, each once, of the 3721 in the enclosing
    /// box. The same in 3D: a ray from 0.5 by 18 on each axis through a 20³
    /// lattice meets the eight cells `{k, k + 1}³` at each of 18 steps, which
    /// share one cell with the next: 18 * 8 - 17 boxes.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_long_ray_is_offered_only_the_cells_along_it() {
        let mut flat = ColliderSet::new(1.0);
        let mut along = Vec::new();
        for x in 0..64u8 {
            for y in 0..64u8 {
                let id = u64::from(x) << 8 | u64::from(y);
                flat.insert(boxed(id, f32::from(x) + 0.5, f32::from(y) + 0.5, 0.3, 0.3));
                if x.abs_diff(y) <= 1 && x.max(y) <= 60 {
                    along.push(id);
                }
            }
        }
        assert_eq!(along.len(), 181);
        let start = Vec2::splat(0.5);
        assert_eq!(offered_along(&flat, start, start, Vec2::splat(60.0)), along);
        // And back the other way, from the far end.
        let end = Vec2::splat(60.5);
        assert_eq!(offered_along(&flat, end, end, Vec2::splat(-60.0)), along);

        let mut deep = ColliderSet::new(1.0);
        let mut along = Vec::new();
        for x in 0..20u8 {
            for y in 0..20u8 {
                for z in 0..20u8 {
                    let id = u64::from(x) << 16 | u64::from(y) << 8 | u64::from(z);
                    deep.insert(Collider::new(
                        id,
                        Shape::Box {
                            half: Vec3::splat(0.3),
                        },
                        Vec3::new(f32::from(x), f32::from(y), f32::from(z)) + Vec3::splat(0.5),
                    ));
                    let (low, high) = (x.min(y).min(z), x.max(y).max(z));
                    if high - low <= 1 && high <= 18 {
                        along.push(id);
                    }
                }
            }
        }
        assert_eq!(along.len(), 18 * 8 - 17);
        let start = Vec3::splat(0.5);
        assert_eq!(offered_along(&deep, start, start, Vec3::splat(18.0)), along);
    }

    /// Seeded sweeps through a lattice dense enough that the set asks its
    /// cells: a box in every cell of a `side`-cell lattice of 1.5-unit
    /// cells, two in three within their cell and the third reaching into
    /// the cells around it, bodies from a point to a box 0.75 across,
    /// starts and motions on quarter units so they end on faces and cell
    /// boundaries exactly, motions up to 12 units an axis and some along
    /// one axis. The whole scene is moved by `offset` along every axis:
    /// 2^14 units out, a step's end rounds by up to a thousandth of a unit.
    ///
    /// Defect: a walk that misses a cell the sweep passes (a step's rounding,
    /// a boundary, a negative direction), offers a collider twice, or drifts
    /// back to the enclosing box. Oracles, in `f64`: every collider the
    /// swept body meets is offered; each is offered once; and every one
    /// offered lies within two cells of the sweep on every axis, since a
    /// step moves the body at most a cell and a collider shares a cell with
    /// the step that offers it (and a twentieth of a unit, which covers the
    /// rounding allowances 2^14 units out: `12ε` of the coordinates).
    fn sweeps_through_a_lattice<V: Vector>(side: u8, sweeps: u16, offset: f32, seed: u64) {
        let cell = 1.5;
        let offset: V = vector([offset; 3]);
        let mut set = ColliderSet::<V>::new(cell);
        let mut at = [0u8; 3];
        let mut id = 0;
        'lattice: loop {
            let centre = at.map(|c| (f32::from(c) - f32::from(side / 2) + 0.5) * cell);
            let half = if id % 3 == 0 { 1.0 } else { 0.3 };
            set.insert(Collider::new(
                id,
                Shape::Box {
                    half: vector([half; 3]),
                },
                offset + vector(centre),
            ));
            id += 1;
            for along in &mut at[..V::AXES] {
                *along += 1;
                if *along < side {
                    continue 'lattice;
                }
                *along = 0;
            }
            break;
        }
        let mut seeded = Seeded(seed);
        let mut narrowed = 0;
        for _ in 0..sweeps {
            let half: V = vector([f32::from(seeded.below(3)) * 0.1875; 3]);
            let start: V = offset + seeded.vector(24);
            let mut motion: V = seeded.vector(48);
            if seeded.below(4) == 0 {
                motion[usize::from(seeded.below(2))] = 0.0;
            }
            let (min, max) = (start - half, start + half);
            let ids = offered_along(&set, min, max, motion);
            let mut once = ids.clone();
            once.dedup();
            assert_eq!(once, ids, "offered twice: {start:?} by {motion:?}");
            for collider in &set {
                let target = box_of(collider);
                let is_offered = ids.binary_search(&collider.id).is_ok();
                if sweep_meets((min, max, motion), target, 0.0) {
                    assert!(is_offered, "{collider:?} missed: {start:?} by {motion:?}");
                }
                if is_offered {
                    let near =
                        sweep_meets((min, max, motion), target, 2.0 * f64::from(cell) + 0.05);
                    assert!(near, "{collider:?} is far from {start:?} by {motion:?}");
                }
            }
            let enclosing = offered(
                &set,
                space::min_each(min, min + motion),
                space::max_each(max, max + motion),
            );
            if ids.len() < enclosing.len() {
                narrowed += 1;
            }
        }
        // The sweeps were not all so short that the enclosing box was the
        // tightest answer: most were offered fewer than it holds.
        assert!(narrowed > sweeps / 2, "{narrowed} of {sweeps}");
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn sweeps_through_a_2d_lattice_are_offered_what_lies_along_them() {
        sweeps_through_a_lattice::<Vec2>(40, 400, 0.0, 0x0992_2d2d_2d2d_2d2d);
        sweeps_through_a_lattice::<Vec2>(40, 400, 16384.0, 0x0992_2d2d_2d2d_2d2e);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn sweeps_through_a_3d_lattice_are_offered_what_lies_along_them() {
        sweeps_through_a_lattice::<Vec3>(20, 150, 0.0, 0x0992_3d3d_3d3d_3d3d);
        sweeps_through_a_lattice::<Vec3>(20, 150, -16384.0, 0x0992_3d3d_3d3d_3d3e);
    }

    /// Defect: a step's end that rounds across a cell's corner from where
    /// the motion is, so the walk steps around a cell the motion cuts
    /// through. Oracle: exact arithmetic, by hand. A ray from
    /// (-180000.03125, 120000.0234375) by (900000.125, -600000.125) is, a
    /// fifth of the way along, at (-0.00625, -0.0015625): just below and
    /// left of the origin, a corner of the 200 000-unit cells it crosses
    /// five of. In `f32` that fifth ends at (0, 0) exactly, so the first
    /// step's box lies in the row above the origin and the second in the
    /// column right of it, and neither meets the cell below and left of
    /// it, which the ray cuts through for 0.004 units. A box in that cell,
    /// reaching to within 0.0035 and 0.001 of the cell's edges, holds that
    /// point, so the walk must offer it; 200 boxes far above keep the set
    /// walking its cells.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_step_end_rounded_across_a_cell_corner_loses_nothing() {
        let mut set = ColliderSet::new(200_000.0);
        let corner = boxed(7, -50.0, -50.0, 49.9965, 49.999);
        set.insert(corner);
        for i in 0..200u8 {
            set.insert(boxed(100 + u64::from(i), f32::from(i), 5e6, 0.5, 0.5));
        }
        // Each sum is an `f32` exactly.
        let start = Vec2::new(-180_000.0 - 0.031_25, 120_000.0 + 0.023_437_5);
        let motion = Vec2::new(900_000.0 + 0.125, -600_000.0 - 0.125);
        // The box does hold the point a fifth of the way along, and so
        // meets the ray.
        let a_fifth = (
            f64::from(start.x) + f64::from(motion.x) / 5.0,
            f64::from(start.y) + f64::from(motion.y) / 5.0,
        );
        let (_, high) = box_of(&corner);
        assert!(a_fifth.0 < f64::from(high.x) && a_fifth.1 < f64::from(high.y));
        assert!(sweep_meets((start, start, motion), box_of(&corner), 0.0));

        assert_eq!(offered_along(&set, start, start, motion), vec![7]);
    }

    /// Seeded scenes of boxes and balls of mixed sizes, one of them a floor
    /// too large to bucket, at cell sizes that do and do not divide their
    /// coordinates, in sets small enough to be scanned and large enough to
    /// be walked.
    ///
    /// Defect: a sweep through a set that meets something other than the
    /// same sweep through every collider. Oracle: the slice, which offers
    /// them all: a cast of a point and of a box, and a ray's spans, are the
    /// same to the bit.
    fn sweeps_match_the_slice<V: Vector>(scenes: u16, seed: u64) {
        let mut seeded = Seeded(seed);
        for scene in 0..scenes {
            let cell = [0.75, 1.0, 2.5][usize::from(scene % 3)];
            let count = [24, 700][usize::from(scene % 2)];
            let mut set = ColliderSet::<V>::new(cell);
            let mut all = Vec::new();
            for id in 0..count {
                let size = f32::from(seeded.below(5) + 1) * 0.25;
                let shape = match id {
                    0 => Shape::Box {
                        half: vector([40.0, 0.5, 40.0]),
                    },
                    _ if id % 5 == 1 => Shape::Ball { radius: size },
                    _ => Shape::Box {
                        half: vector([size, 1.5 - size, size]),
                    },
                };
                let collider = Collider::new(id, shape, seeded.vector(80));
                set.insert(collider);
                all.push(collider);
            }
            for _ in 0..12 {
                let start: V = seeded.vector(80);
                let mut motion: V = seeded.vector(120);
                if seeded.below(4) == 0 {
                    motion[usize::from(seeded.below(2))] = 0.0;
                }
                let point = Shape::Box { half: V::ZERO };
                let body = Shape::Box {
                    half: vector([0.25, 0.5, 0.25]),
                };
                for body in [point, body] {
                    let through_set = cast(&body, start, motion, &set, ALL_LAYERS).unwrap();
                    let through_all = cast(&body, start, motion, all.as_slice(), ALL_LAYERS);
                    let bits = |hit: crate::Hit<V>| (hit.t.to_bits(), hit.normal, hit.id);
                    assert_eq!(
                        through_set.map(bits),
                        through_all.unwrap().map(bits),
                        "scene {scene}: {start:?} by {motion:?}"
                    );
                }
                assert_eq!(
                    ray_spans(start, motion, &set, ALL_LAYERS),
                    ray_spans(start, motion, all.as_slice(), ALL_LAYERS),
                    "scene {scene}: {start:?} by {motion:?}"
                );
            }
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn long_2d_sweeps_through_a_set_match_the_slice() {
        sweeps_match_the_slice::<Vec2>(36, 0x0992_51ce_2d2d_2d2d);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn long_3d_sweeps_through_a_set_match_the_slice() {
        sweeps_match_the_slice::<Vec3>(36, 0x0992_51ce_3d3d_3d3d);
    }

    /// Defect: a sweep whose motion crosses more cells than a walk could
    /// ever step (4e12 here, and 3e38 units over cells of 1e-3) walking
    /// them, or refusing. Oracle: the contract (a set never refuses, and
    /// its work is bounded by its colliders): the sweep returns, offering
    /// the box that lies on it, in a set of three and in one of 4099. An
    /// infinite motion addresses no cells.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_sweep_longer_than_any_walk_is_answered_by_scanning() {
        let mut set = ColliderSet::new(1.0);
        set.insert(boxed(0, 0.0, 0.0, 0.5, 0.5));
        set.insert(boxed(1, 2e12, 2e12, 5e5, 5e5));
        set.insert(boxed(2, -9.0, 4.0, 0.5, 0.5));
        let (start, far) = (Vec2::splat(-0.25), Vec2::splat(4e12));
        for set in [set.clone(), crowded(&set)] {
            let mut ids = offered_along(&set, start, start, far);
            ids.retain(|&id| id < CROWD);
            assert_eq!(ids, vec![0, 1]);
            assert!(offered_along(&set, start, start, Vec2::new(f32::INFINITY, 0.0)).is_empty());
        }
        let mut fine = ColliderSet::new(1e-3);
        fine.insert(boxed(0, 1e30, 0.0, 1.0, 1.0));
        let ids = offered_along(&fine, Vec2::ZERO, Vec2::ZERO, Vec2::new(3e38, 0.0));
        assert_eq!(ids, vec![0]);
    }
}
