//! Deforming instance BLAS cache, coherent ray-snapshot ownership, and
//! starvation-free per-frame recurring vertex budgeting (`rays-and-culling.md`,
//! D-226).
use super::super::distance;
use super::build::{
    self, BlasBuild, BuildLists, Built, GeometryStart, SnapshotCopy, create, fits, geometries,
    vertices,
};
use crate::content::identity::{Identity, InstanceId};
use crate::scene::instances::{Instance, Instances};
use crate::scene::models::Models;
use crate::scene::ray_class::RayClass;
use crate::scene::rays::SceneRays;
use crate::scene::static_edits::posed_bounds;
use crate::shading::RayQueryForm;
use crate::shading::deformation::DEFORMED_POSITION_WORDS;
use glam::Vec3;
use std::collections::HashMap;
use std::ops::Range;

/// Independent per-frame eligible-vertex budget for recurring pose-only
/// deformed BLAS rebuilds. Initial builds and geometry/opacity invalidations
/// run outside it; deferred instances retain their last committed BLAS and
/// matching ray-geometry snapshot.
pub(in crate::scene::rays) const MOST_DEFORMED_VERTICES_PER_FRAME: u32 = 100_000;

/// Distance threshold in multiples of posed-bounds diagonal past which a
/// pose-only deformed BLAS rebuild waits one additional submitted traced frame
/// before becoming eligible.
const DISTANT_DIAGONALS: f32 = 16.0;

/// Persistent snapshot range in the ray-instance buffer (`binding 2`), laying
/// out all deformed positions followed by all deformed normals/tangents for
/// `vertices` vertices.
struct SnapshotSlot {
    range: Range<u32>,
    vertices: u32,
}

impl SnapshotSlot {
    fn positions(&self) -> u32 {
        self.range.start
    }

    fn normals(&self) -> u32 {
        self.range.start + self.vertices * DEFORMED_POSITION_WORDS
    }
}

/// Committed BLAS state for one deforming instance.
enum DeformedBlas {
    Built {
        blas: wgpu::Blas,
        geometry: u64,
        revision: u64,
        candidate_masks: bool,
        last_built_tick: u64,
        has_snapshot: bool,
        #[cfg(any(test, feature = "diagnostics"))]
        triangles: u64,
    },
    LeftOut {
        geometry: u64,
    },
}

/// One pose-dirty deforming instance competing for the recurring vertex budget.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecurringCandidate {
    pub id: InstanceId,
    pub distance: f32,
    pub last_built_tick: u64,
    pub vertices: u32,
}

/// Hardware ray representation resolved for one deforming instance this frame.
pub(in super::super) struct ResolvedDeformed {
    pub id: InstanceId,
    pub blas: wgpu::Blas,
    pub effective_revision: u64,
    pub snapshot_positions: u32,
    pub snapshot_normals: u32,
    pub rebuilt: bool,
}

/// Selects which `candidates` rebuild this frame within `budget` vertices.
///
/// Under contention, alternates the first guaranteed admission between nearest
/// (`prefer_oldest == false`) and least recently rebuilt (`prefer_oldest == true`),
/// admitting that instance regardless of vertex count, then fills remaining
/// capacity nearest-first with any candidate that fits. Returns
/// `(admitted_count, contested)` with the admitted candidates placed in
/// `candidates[..admitted_count]`.
pub(super) fn select_recurring(
    candidates: &mut [RecurringCandidate],
    budget: u32,
    prefer_oldest: bool,
) -> (usize, bool) {
    if candidates.is_empty() {
        return (0, false);
    }
    let first = if prefer_oldest {
        candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.last_built_tick
                    .cmp(&b.last_built_tick)
                    .then(a.distance.total_cmp(&b.distance))
                    .then(a.id.index().cmp(&b.id.index()))
            })
            .expect("non-empty")
            .0
    } else {
        candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.distance
                    .total_cmp(&b.distance)
                    .then(a.last_built_tick.cmp(&b.last_built_tick))
                    .then(a.id.index().cmp(&b.id.index()))
            })
            .expect("non-empty")
            .0
    };
    candidates.swap(0, first);
    candidates[1..].sort_unstable_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then(a.last_built_tick.cmp(&b.last_built_tick))
            .then(a.id.index().cmp(&b.id.index()))
    });
    let mut spent = candidates[0].vertices;
    let mut admitted = 1usize;
    let mut contested = false;
    for i in 1..candidates.len() {
        let next = candidates[i].vertices;
        if spent.saturating_add(next) <= budget {
            candidates.swap(admitted, i);
            spent = spent.saturating_add(next);
            admitted += 1;
        } else {
            contested = true;
        }
    }
    (admitted, contested)
}

/// Cache, snapshot ranges, and recurring scheduler for deforming instances.
pub(super) struct DeformedBlases {
    entries: HashMap<InstanceId, DeformedBlas>,
    snapshots: HashMap<InstanceId, SnapshotSlot>,
    /// Monotonic submitted hardware-traced frame counter, starting at 1 so
    /// committed ticks are always non-zero.
    clock: u64,
    /// Alternates the first guaranteed selection under contention between
    /// nearest-first (`false`) and oldest-first (`true`).
    prefer_oldest_next: bool,
    /// Whether the prepared frame had at least one deferred recurring candidate.
    frame_contested: bool,
    /// Reusable per-frame scratch (AR-14).
    candidates: Vec<RecurringCandidate>,
    #[cfg(test)]
    budget_override: Option<u32>,
}

impl Default for DeformedBlases {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            snapshots: HashMap::new(),
            clock: 1,
            prefer_oldest_next: false,
            frame_contested: false,
            candidates: Vec::new(),
            #[cfg(test)]
            budget_override: None,
        }
    }
}

impl DeformedBlases {
    fn budget(&self) -> u32 {
        #[cfg(test)]
        if let Some(budget) = self.budget_override {
            return budget;
        }
        MOST_DEFORMED_VERTICES_PER_FRAME
    }

    #[cfg(test)]
    pub fn set_budget_override(&mut self, budget: Option<u32>) {
        self.budget_override = budget;
    }

    /// Drops entries and frees ray-snapshot ranges for removed instances or
    /// instances whose models no longer trace.
    pub fn forget_removed(&mut self, models: &Models, instances: &Instances, rays: &mut SceneRays) {
        let keep = |id: InstanceId| {
            instances.slots.get(id).is_some_and(|instance| {
                instance.deformation.is_some()
                    && models
                        .slots
                        .get(instance.state.model)
                        .is_some_and(|model| model.ray_class != RayClass::None)
            })
        };
        self.entries.retain(|&id, _| keep(id));
        self.snapshots.retain(|&id, slot| {
            if keep(id) {
                true
            } else {
                rays.free_snapshot(std::mem::replace(&mut slot.range, 0..0));
                false
            }
        });
    }

    /// Frees every retained snapshot range when hardware ray tracing is turned off.
    pub fn free_all_snapshots(&mut self, rays: &mut SceneRays) {
        for (_, slot) in self.snapshots.drain() {
            rays.free_snapshot(slot.range);
        }
    }

    /// Ensures `id` has a snapshot range sized for `vertex_count` vertices,
    /// freeing and reallocating only on vertex-count change.
    fn ensure_snapshot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        id: InstanceId,
        vertex_count: u32,
    ) -> Option<(u32, u32)> {
        if let Some(slot) = self.snapshots.get(&id)
            && slot.vertices == vertex_count
        {
            return Some((slot.positions(), slot.normals()));
        }
        if let Some(old) = self.snapshots.remove(&id) {
            rays.free_snapshot(old.range);
        }
        let range = rays.allocate_snapshot(device, queue, vertex_count)?;
        let slot = SnapshotSlot {
            range,
            vertices: vertex_count,
        };
        let coords = (slot.positions(), slot.normals());
        self.snapshots.insert(id, slot);
        Some(coords)
    }

    /// Resolves every live capture-visible deforming instance in `deforming`,
    /// scheduling immediate builds outside the recurring budget and selecting
    /// pose-only rebuilds within it.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_all(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        limits: &wgpu::Limits,
        models: &Models,
        instances: &Instances,
        rays: &mut SceneRays,
        deforming: &[InstanceId],
        max_admitted: usize,
        eye: Vec3,
        form: RayQueryForm,
        builds: &mut Vec<BlasBuild>,
        spare_lists: &mut Vec<BuildLists>,
        resolved: &mut Vec<ResolvedDeformed>,
    ) -> u32 {
        resolved.clear();
        self.candidates.clear();
        self.frame_contested = false;
        let mut left_out = 0u32;

        for (idx, &id) in deforming.iter().enumerate() {
            if resolved.len() + self.candidates.len() >= max_admitted {
                left_out += (deforming.len() - idx) as u32;
                break;
            }
            let instance = instances.slots.get(id).expect("a live instance");
            let model = models
                .slots
                .get(instance.state.model)
                .expect("an instance's model lives");
            let deformation = instance.deformation.as_ref().expect("a deforming instance");
            let rig = model.deformation.as_ref().expect("a deforming model");
            let candidate_masks =
                form == RayQueryForm::Candidates && model.ray_class == RayClass::Masked;

            if matches!(
                self.entries.get(&id),
                Some(DeformedBlas::LeftOut { geometry }) if *geometry == model.blas_revision
            ) {
                left_out += 1;
                continue;
            }

            let snapshot = self.ensure_snapshot(device, queue, rays, id, rig.vertices);
            let (snap_pos, snap_norm) = snapshot.unwrap_or((0, 0));

            let compatible = match self.entries.get(&id) {
                Some(DeformedBlas::Built {
                    blas,
                    geometry,
                    revision,
                    candidate_masks: prev_masks,
                    last_built_tick,
                    has_snapshot,
                    ..
                }) if *geometry == model.blas_revision && *prev_masks == candidate_masks => {
                    Some((blas.clone(), *revision, *last_built_tick, *has_snapshot))
                }
                _ => None,
            };

            if let Some((blas, built_rev, last_built_tick, has_snapshot)) = compatible {
                // Exact reuse when pose is unchanged and snapshot availability matches.
                if built_rev == deformation.revision && has_snapshot == snapshot.is_some() {
                    resolved.push(ResolvedDeformed {
                        id,
                        blas,
                        effective_revision: built_rev,
                        snapshot_positions: snap_pos,
                        snapshot_normals: snap_norm,
                        rebuilt: false,
                    });
                    continue;
                }
                // Only defer when a committed snapshot already holds the built pose.
                if has_snapshot && snapshot.is_some() {
                    let bounds = posed_bounds(instance.bounds(model), instance.state.pose);
                    let dist = distance(eye, bounds);
                    let diag = (bounds[1] - bounds[0]).length();
                    let distant = diag > 0.0 && dist >= DISTANT_DIAGONALS * diag;
                    if distant && self.clock.saturating_sub(last_built_tick) < 2 {
                        resolved.push(ResolvedDeformed {
                            id,
                            blas,
                            effective_revision: built_rev,
                            snapshot_positions: snap_pos,
                            snapshot_normals: snap_norm,
                            rebuilt: false,
                        });
                        continue;
                    }
                    self.candidates.push(RecurringCandidate {
                        id,
                        distance: dist,
                        last_built_tick,
                        vertices: vertices(model),
                    });
                    continue;
                }
                // No coherent snapshot: rebuild current geometry immediately.
                self.push_build(
                    id,
                    instance,
                    model,
                    blas,
                    candidate_masks,
                    snapshot,
                    form,
                    builds,
                    spare_lists,
                    resolved,
                );
                continue;
            }

            // First build or incompatible geometry/opacity: build immediately outside budget.
            let (mut sizes, starts) = spare_lists.pop().unwrap_or_default();
            sizes.extend(build::sizes(model, form));
            let blas = if fits(geometries(model).map(|(_, mesh)| mesh), limits) {
                create(
                    device,
                    "scene deformed BLAS",
                    &sizes,
                    wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
                )
            } else {
                None
            };
            let Some(blas) = blas else {
                sizes.clear();
                spare_lists.push((sizes, starts));
                if let Some(old) = self.snapshots.remove(&id) {
                    rays.free_snapshot(old.range);
                }
                self.entries.insert(
                    id,
                    DeformedBlas::LeftOut {
                        geometry: model.blas_revision,
                    },
                );
                left_out += 1;
                continue;
            };
            self.push_build_with_sizes(
                id,
                instance,
                model,
                blas,
                candidate_masks,
                snapshot,
                sizes,
                starts,
                builds,
                resolved,
            );
        }

        // Schedule recurring pose-only candidates within the recurring vertex budget.
        let budget = self.budget();
        let prefer_oldest = self.prefer_oldest_next;
        let (admitted, contested) = select_recurring(&mut self.candidates, budget, prefer_oldest);
        self.frame_contested = contested;

        for i in 0..self.candidates.len() {
            let candidate = self.candidates[i];
            let id = candidate.id;
            let instance = instances.slots.get(id).expect("a live instance");
            let model = models
                .slots
                .get(instance.state.model)
                .expect("an instance's model lives");
            let candidate_masks =
                form == RayQueryForm::Candidates && model.ray_class == RayClass::Masked;
            let (blas, built_rev) = match self.entries.get(&id) {
                Some(DeformedBlas::Built { blas, revision, .. }) => (blas.clone(), *revision),
                _ => unreachable!("recurring candidate must have a committed BLAS"),
            };
            let snapshot = self
                .snapshots
                .get(&id)
                .map(|slot| (slot.positions(), slot.normals()));
            let (snap_pos, snap_norm) = snapshot.unwrap_or((0, 0));
            if i < admitted {
                self.push_build(
                    id,
                    instance,
                    model,
                    blas,
                    candidate_masks,
                    snapshot,
                    form,
                    builds,
                    spare_lists,
                    resolved,
                );
            } else {
                resolved.push(ResolvedDeformed {
                    id,
                    blas,
                    effective_revision: built_rev,
                    snapshot_positions: snap_pos,
                    snapshot_normals: snap_norm,
                    rebuilt: false,
                });
            }
        }

        left_out
    }

    #[allow(clippy::too_many_arguments)]
    fn push_build(
        &self,
        id: InstanceId,
        instance: &Instance,
        model: &crate::scene::models::Model,
        blas: wgpu::Blas,
        candidate_masks: bool,
        snapshot: Option<(u32, u32)>,
        form: RayQueryForm,
        builds: &mut Vec<BlasBuild>,
        spare_lists: &mut Vec<BuildLists>,
        resolved: &mut Vec<ResolvedDeformed>,
    ) {
        let (mut sizes, starts) = spare_lists.pop().unwrap_or_default();
        sizes.extend(build::sizes(model, form));
        self.push_build_with_sizes(
            id,
            instance,
            model,
            blas,
            candidate_masks,
            snapshot,
            sizes,
            starts,
            builds,
            resolved,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_build_with_sizes(
        &self,
        id: InstanceId,
        instance: &Instance,
        model: &crate::scene::models::Model,
        blas: wgpu::Blas,
        candidate_masks: bool,
        snapshot: Option<(u32, u32)>,
        sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
        mut starts: Vec<GeometryStart>,
        builds: &mut Vec<BlasBuild>,
        resolved: &mut Vec<ResolvedDeformed>,
    ) {
        let deformation = instance.deformation.as_ref().expect("a deforming instance");
        let rig = model.deformation.as_ref().expect("a deforming model");
        starts.clear();
        starts.extend(geometries(model).map(|(mesh, words)| {
            let positions = deformation.positions(rig, mesh);
            debug_assert_eq!(
                positions % DEFORMED_POSITION_WORDS,
                0,
                "positions are aligned"
            );
            GeometryStart {
                first_vertex: positions / DEFORMED_POSITION_WORDS,
                first_index: words.indices,
            }
        }));
        let (src_positions, src_normals) = deformation.snapshot_words();
        let snapshot_copy = snapshot.map(|(dst_positions, dst_normals)| SnapshotCopy {
            src_positions,
            src_normals,
            dst_positions,
            dst_normals,
            vertices: rig.vertices,
        });
        let (snap_pos, snap_norm) = snapshot.unwrap_or((0, 0));
        builds.push(BlasBuild {
            built: Built::Deformed {
                id,
                geometry: model.blas_revision,
                revision: deformation.revision,
                candidate_masks,
                has_snapshot: snapshot_copy.is_some(),
            },
            blas: blas.clone(),
            sizes,
            starts,
            stride: u64::from(DEFORMED_POSITION_WORDS) * 4,
            snapshot_copy,
        });
        resolved.push(ResolvedDeformed {
            id,
            blas,
            effective_revision: deformation.revision,
            snapshot_positions: snap_pos,
            snapshot_normals: snap_norm,
            rebuilt: true,
        });
    }

    /// Commits one rebuilt deforming instance's BLAS at the current submitted tick.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_build(
        &mut self,
        id: InstanceId,
        blas: wgpu::Blas,
        geometry: u64,
        revision: u64,
        candidate_masks: bool,
        has_snapshot: bool,
        #[cfg(any(test, feature = "diagnostics"))] triangles: u64,
    ) {
        let tick = self.clock;
        self.entries.insert(
            id,
            DeformedBlas::Built {
                blas,
                geometry,
                revision,
                candidate_masks,
                last_built_tick: tick,
                has_snapshot,
                #[cfg(any(test, feature = "diagnostics"))]
                triangles,
            },
        );
    }

    /// Advances the scheduling clock and contention parity after a submitted
    /// hardware-traced frame (including reuse-only frames).
    pub fn finish_traced_frame(&mut self) {
        self.clock = self.clock.wrapping_add(1);
        if self.frame_contested {
            self.prefer_oldest_next = !self.prefer_oldest_next;
            self.frame_contested = false;
        }
    }

    /// Discards prepared contention state on a skipped or abandoned frame.
    pub fn cancel_frame(&mut self) {
        self.frame_contested = false;
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn held(&self) -> impl Iterator<Item = u64> + '_ {
        self.entries.values().filter_map(|blas| match blas {
            DeformedBlas::Built { triangles, .. } => Some(*triangles),
            DeformedBlas::LeftOut { .. } => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{RecurringCandidate, select_recurring};
    use crate::content::identity::{Identity, InstanceId};
    use wasm_bindgen_test::wasm_bindgen_test;

    fn candidate(
        index: usize,
        distance: f32,
        last_built_tick: u64,
        vertices: u32,
    ) -> RecurringCandidate {
        RecurringCandidate {
            id: InstanceId::issue(index, 1),
            distance,
            last_built_tick,
            vertices,
        }
    }

    // Plausible defects: oversized first candidate skipped so it never updates;
    // oldest-first reservation ignored under contention so distant animated
    // characters starve indefinitely; tie-breaking nondeterministic; or
    // remaining capacity not filled nearest-first with smaller candidates that fit.
    #[wasm_bindgen_test(unsupported = test)]
    fn deformed_budget_guarantees_near_and_oldest_progress() {
        // Oversized near candidate is still admitted first; smaller ones that fit follow.
        let mut list = vec![
            candidate(0, 2.0, 5, 500),
            candidate(1, 5.0, 1, 200),
            candidate(2, 3.0, 3, 200),
        ];
        let (admitted, contested) = select_recurring(&mut list, 300, false);
        assert_eq!(admitted, 1);
        assert!(contested);
        assert_eq!(list[0].id.index(), 0);

        // Next contested frame alternates to oldest-first, servicing instance 1.
        let (admitted, contested) = select_recurring(&mut list, 300, true);
        assert_eq!(admitted, 1);
        assert!(contested);
        assert_eq!(list[0].id.index(), 1);

        // Smaller candidates pack into remaining budget nearest-first.
        let mut pack = vec![
            candidate(10, 1.0, 5, 100),
            candidate(11, 2.0, 5, 250),
            candidate(12, 3.0, 5, 150),
            candidate(13, 4.0, 5, 50),
        ];
        let (admitted, contested) = select_recurring(&mut pack, 300, false);
        assert_eq!(admitted, 3);
        assert!(contested);
        let chosen: Vec<usize> = pack[..admitted].iter().map(|c| c.id.index()).collect();
        assert_eq!(chosen, [10, 12, 13]);

        // Bounded service latency across 2N contested frames for N=5 continuously dirty characters.
        let n = 5usize;
        let mut last_tick = vec![1u64; n];
        let mut prefer_oldest = false;
        let mut max_wait = 0u64;
        for tick in 2..=30u64 {
            let mut items: Vec<_> = (0..n)
                .map(|i| candidate(i, (i + 1) as f32 * 2.0, last_tick[i], 200))
                .collect();
            let (admitted, contested) = select_recurring(&mut items, 250, prefer_oldest);
            assert_eq!(admitted, 1);
            assert!(contested);
            let served = items[0].id.index();
            last_tick[served] = tick;
            for &built_at in &last_tick {
                max_wait = max_wait.max(tick - built_at);
            }
            prefer_oldest = !prefer_oldest;
        }
        assert!(
            max_wait <= (2 * n) as u64,
            "max outstanding wait {max_wait} exceeded 2N={}",
            2 * n
        );
    }
}
