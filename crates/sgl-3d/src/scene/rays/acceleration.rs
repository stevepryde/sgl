//! The hardware path's acceleration structures (the architecture's Hardware
//! ray tracing): beside the portable BVHs, where the device has ray queries
//! (`supported`), a BLAS for each model that does not deform and whose
//! class the form in effect traces (`RayClass::traced`: an opaque model's
//! under either, a masked model's under the candidate form), one for each
//! deforming instance over its deformed positions, and a TLAS over the
//! instance entries. After deformation, `encode` records the required
//! builds in one call. Like Bevy b56fc29
//! (`crates/bevy_solari/src/scene/binder.rs` 74–81, 265–267)
//! and Wicked Engine 2ff1d9e (`wiRenderer.cpp`,
//! `UpdateRaytracingAccelerationStructures`), rebuild the TLAS whole, but
//! skip that work when the admitted inputs still match the submitted build
//! (#1125). Only `finish_frame` commits builds. The BLAS budget and
//! compaction live in `blas`.
use crate::content::identity::{Identity, InstanceId};
use crate::content::instance::Mobility;
use crate::scene::instances::Instances;
use crate::scene::models::Models;
use crate::scene::ray_class::RayClass;
use crate::scene::static_edits::posed_bounds;
use crate::shading::RayQueryForm;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

mod blas;
mod tlas;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) use blas::MOST_VERTICES_PER_FRAME;
pub(crate) use tlas::{Tlas, TlasBinding};

use blas::{BlasBuild, Blases, ResolvedDeformed};

/// Mobility bits, selected as the portable path selects its instance BVHs.
pub(crate) const MASK_STATIC: u8 = 1;
pub(crate) const MASK_MOVING: u8 = 2;
pub(crate) const MASK_DDGI: u8 = 0x10;

/// Wicked's purpose masks (2ff1d9e, wiRenderer.h 38–40), preserving
/// mobility within each purpose. Any overlap admits an instance, so
/// directional rays select only the shifted bits (scene_hardware_trace).
fn instance_mask(mobility: Mobility, directional_caster: bool) -> u8 {
    let mut kind = if mobility.is_moving() {
        MASK_MOVING
    } else {
        MASK_STATIC
    };
    if mobility.contributes_to_gi() {
        kind |= MASK_DDGI;
    }
    if directional_caster {
        kind | (kind << 2)
    } else {
        kind
    }
}

/// Instances a TLAS instance's 24-bit custom index can name: an entry at a
/// higher index is left out (wgpu 30 refuses a larger custom index,
/// `wgpu-core` `command/ray_tracing.rs` 236–240).
const CUSTOM_INDICES: usize = 1 << 24;

/// Whether `device` traces rays in hardware: it has wgpu's experimental ray
/// queries (`graphics_device::ray_tracing_features`) and the
/// acceleration-structure limits `graphics_device::limits` requests.
pub(crate) fn supported(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        && limits.max_blas_primitive_count > 0
        && limits.max_blas_geometry_count > 0
        && limits.max_tlas_instance_count > 0
        && limits.max_acceleration_structures_per_shader_stage > 0
}

/// What the last rendered frame's hardware ray tracing held
/// (`Renderer::ray_tracing_stats`), counted over the capture-visible
/// instances rays stop at (those whose model has a mesh that is not
/// blended); zero for a frame that traced no hardware rays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayTracingStats {
    /// Instances the scene's TLAS held.
    pub hardware: u32,
    /// Instances that do not deform and that the TLAS did not hold, which
    /// the portable BVHs cover: those whose model has a masked mesh (under
    /// the baseline form, which Vulkan and DX12 run), whose model's BLAS is
    /// pending, or that were left out.
    pub portable: u32,
    /// Instances left out of the TLAS because the device could not hold
    /// them: a model or instance beyond its acceleration-structure limits,
    /// or a structure its memory could not hold.
    pub left_out: u32,
}

/// Actual coverage after the build budget and TLAS capacity cut.
#[derive(Clone, Copy, Default)]
pub(crate) struct RayCoverage {
    pub portable: bool,
    pub masked_in_tlas: bool,
}

/// Inputs wgpu's TLAS instance does not expose. Model builds and completed
/// compactions replace the BLAS. Only a deformation can rebuild one in
/// place, at a new revision.
#[derive(Clone, PartialEq)]
struct TlasSource {
    id: InstanceId,
    // A displaced candidate only gets its BLAS after the TLAS capacity cut.
    blas: Option<wgpu::Blas>,
    deformation: Option<u64>,
}

struct TlasEntry {
    source: TlasSource,
    pose: Mat4,
    mask: u8,
    masked: bool,
    deformed_rebuilt: bool,
}

/// Orders `entries` so that those the TLAS keeps come first, and returns
/// how many it keeps: none whose entry `index` is past the 24-bit custom
/// index, and, where more remain than `capacity`, the nearest the camera by
/// `distance`, so the farthest are left out. Sorts in place, entries of
/// equal key by their `index`, so it needs no buffer (AR-14).
fn keep<T>(
    entries: &mut [T],
    capacity: usize,
    index: impl Fn(&T) -> usize,
    distance: impl Fn(&T) -> f32,
) -> usize {
    let unnamed = |entry: &T| index(entry) >= CUSTOM_INDICES;
    if entries.iter().any(unnamed) {
        entries.sort_unstable_by_key(|entry| (unnamed(entry), index(entry)));
    }
    let named = entries.partition_point(|entry| !unnamed(entry));
    if named <= capacity {
        return named;
    }
    // Distances are nonnegative, so their bits order as they do.
    entries[..named]
        .sort_unstable_by_key(|entry| (distance(entry).max(0.).to_bits(), index(entry)));
    capacity
}

/// The work of the frame being rendered, which `encode` records and
/// `finish_frame` commits once recorded.
struct FrameWork {
    builds: Vec<BlasBuild>,
    encoded: AtomicBool,
}

/// A scene's acceleration structures, which it holds while hardware ray
/// tracing is in effect on a device that has it.
pub(crate) struct AccelerationStructures {
    blases: Blases,
    tlas: Option<Tlas>,
    capacity: usize,
    /// Paired with the CPU descriptors in `tlas`, in slot order. Once any
    /// input changes they stay uncommitted until a recorded build finishes.
    sources: Vec<TlasSource>,
    tlas_committed: bool,
    coverage: RayCoverage,
    /// The last prepared TLAS's mobility per entry, zero for an absent entry,
    /// and scratch for the next frame (AR-14).
    masks: Vec<u8>,
    spare_masks: Vec<u8>,
    held_statics: usize,
    /// Changes only when the set of static entries in the TLAS changes.
    static_coverage_revision: u64,
    /// Committed and prepared revisions of DDGI-visible deforming geometry
    /// (changes when an admitted deformed BLAS builds or membership changes).
    deformed_ray_revision: u64,
    prepared_deformed_ray_revision: u64,
    committed_deformed_ids: Vec<InstanceId>,
    frame_deformed_ids: Vec<InstanceId>,
    /// True between `prepare` and `finish_frame`/`skip_frame` for a hardware-traced frame.
    frame_traced: bool,
    has_displaced: bool,
    frame: Option<FrameWork>,
    /// What `prepare` gathers, kept between frames so that it allocates
    /// nothing once they have grown (AR-14), and emptied after each: the
    /// traced and the deforming instances, and the instances the TLAS may
    /// hold.
    traced: Vec<InstanceId>,
    deforming: Vec<InstanceId>,
    resolved_deformed: Vec<ResolvedDeformed>,
    held_entries: Vec<TlasEntry>,
    /// The builds' list of the last committed or skipped frame, empty.
    spare_builds: Vec<BlasBuild>,
    /// `encode`'s lists, empty between frames (AR-14).
    encoding: Mutex<Encoding>,
}

/// The build entries `encode` passes wgpu, and each entry's geometry list,
/// kept empty between frames so that they hold no borrow.
#[derive(Default)]
struct Encoding {
    entries: Vec<wgpu::BlasBuildEntry<'static>>,
    geometries: Vec<Vec<wgpu::BlasTriangleGeometry<'static>>>,
}

/// `list`, emptied, as a list of the same type under other lifetimes,
/// keeping its room: the collect reuses the allocation in place, since the
/// two types have one layout.
fn relend<T, U>(mut list: Vec<T>) -> Vec<U> {
    list.clear();
    list.into_iter().map(|_| unreachable!("emptied")).collect()
}

/// The distance from `eye` to the box `bounds`, zero inside it.
fn distance(eye: Vec3, [min, max]: [Vec3; 2]) -> f32 {
    eye.distance(eye.clamp(min, max))
}

/// `create`'s result, unless the device ran out of memory making it: an
/// out-of-memory error scope around it, which native wgpu reports when it
/// is popped. Used for hardware structures and native ray buffer growth.
pub(super) fn allocated<T>(device: &wgpu::Device, create: impl FnOnce() -> T) -> Option<T> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let created = create();
    let mut error = std::pin::pin!(scope.pop());
    match error
        .as_mut()
        .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    {
        std::task::Poll::Ready(None) => Some(created),
        std::task::Poll::Ready(Some(_)) | std::task::Poll::Pending => None,
    }
}

/// A 3×4 row-major affine transform of `pose`, as a TLAS instance takes it
/// (Bevy's `tlas_transform`, `binder.rs` 449–453).
fn tlas_transform(pose: Mat4) -> [f32; 12] {
    pose.transpose().to_cols_array()[..12]
        .try_into()
        .expect("a 3×4 transform")
}

impl AccelerationStructures {
    /// Empty structures, with a TLAS of one instance; none when the device
    /// cannot hold it.
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        Some(Self {
            blases: Blases::default(),
            tlas: Some(Tlas::new(device, 1)?),
            capacity: 1,
            sources: Vec::new(),
            tlas_committed: false,
            coverage: RayCoverage::default(),
            masks: Vec::new(),
            spare_masks: Vec::new(),
            held_statics: 0,
            static_coverage_revision: crate::scene::next_generation(),
            deformed_ray_revision: crate::scene::next_generation(),
            prepared_deformed_ray_revision: 0,
            committed_deformed_ids: Vec::new(),
            frame_deformed_ids: Vec::new(),
            frame_traced: false,
            has_displaced: false,
            frame: None,
            traced: Vec::new(),
            deforming: Vec::new(),
            resolved_deformed: Vec::new(),
            held_entries: Vec::new(),
            spare_builds: Vec::new(),
            encoding: Mutex::default(),
        })
    }

    /// Before a frame that builds the structures for `form`, seen from
    /// `eye`: takes the compactions the GPU has finished, chooses the
    /// BLASes the frame builds (pending models under the budget, replaced
    /// and re-pended ones and deforming instances outside it) and sets the
    /// TLAS's instances, as many as the device holds, its capacity grown
    /// with the instance entries (`entries`). A frame rendered before it
    /// and never finished is abandoned: its work is chosen again.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (models, instances, rays): (&Models, &Instances, &mut super::SceneRays),
        (entries, eye, form): (&mut super::instances::RayInstances, Vec3, RayQueryForm),
    ) -> Option<RayTracingStats> {
        if self.tlas.is_none() {
            self.tlas = Some(Tlas::new(device, self.capacity).or_else(|| {
                self.capacity = 1;
                Tlas::new(device, 1)
            })?);
        }
        let limits = device.limits();
        // The last frame's builds' list, emptied, for this frame's.
        let mut builds = match self.frame.take() {
            Some(frame) => frame.builds,
            None => std::mem::take(&mut self.spare_builds),
        };
        for build in builds.drain(..) {
            self.blases.abandon(build);
        }
        self.blases.cancel_deformed_frame();
        self.frame_traced = false;
        let mut displaced = false;
        self.blases.forget_removed(models, instances, rays, form);
        self.blases.compact(device, queue);
        self.reserve(device, &limits, entries.capacity());
        let mut stats = RayTracingStats::default();
        // The capture-visible instances rays stop at, by what holds them.
        let (mut traced, mut deforming, mut resolved_deformed, mut held) = (
            std::mem::take(&mut self.traced),
            std::mem::take(&mut self.deforming),
            std::mem::take(&mut self.resolved_deformed),
            std::mem::take(&mut self.held_entries),
        );
        for (id, instance) in instances.slots.iter() {
            let model = models
                .slots
                .get(instance.state.model)
                .expect("an instance's model lives");
            if !instance.state.capture_visible
                || model.ray_class == RayClass::None
                || instance.ray_inactive()
            {
                continue;
            }
            entries.set_geometry_map(id.index(), model.geometry_map());
            if instance.deformation.is_some() {
                if id.index() < CUSTOM_INDICES {
                    deforming.push(id);
                } else {
                    stats.left_out += 1;
                }
            } else if !model.ray_class.traced(form) {
                // Baseline masked instances only need the portable tree.
                stats.portable += 1;
            } else if instance.displaced().is_some() {
                displaced = true;
                held.push(TlasEntry {
                    source: TlasSource {
                        id,
                        blas: None,
                        deformation: None,
                    },
                    pose: instance.state.pose,
                    mask: instance_mask(instance.mobility, model.ray_directional_caster),
                    masked: model.ray_class == RayClass::Masked,
                    deformed_rebuilt: false,
                });
            } else {
                traced.push(id);
            }
        }
        self.blases.choose_models(
            device,
            &limits,
            (models, instances),
            &traced,
            (eye, form),
            &mut builds,
        );
        for &id in &traced {
            let instance = instances.slots.get(id).expect("a live instance");
            let model = instance.state.model;
            let Some(blas) = self.blases.model(models, model) else {
                stats.portable += 1;
                stats.left_out += u32::from(self.blases.left_out(models, model));
                continue;
            };
            let model = models.get(model).expect("a live model");
            held.push(TlasEntry {
                source: TlasSource {
                    id,
                    blas: Some(blas.clone()),
                    deformation: None,
                },
                pose: instance.state.pose,
                mask: instance_mask(instance.mobility, model.ray_directional_caster),
                masked: model.ray_class == RayClass::Masked,
                deformed_rebuilt: false,
            });
        }
        // Order deforming instances nearest-first when they exceed TLAS capacity
        // so `prepare_deformed` stops after `self.capacity` successful admissions
        // and naturally backfills if a nearer instance fails BLAS limits or allocation.
        if deforming.len() > self.capacity {
            deforming.sort_unstable_by(|&a, &b| {
                let dist = |id: InstanceId| {
                    let inst = instances.slots.get(id).expect("a live instance");
                    let model = models.slots.get(inst.state.model).expect("a live model");
                    distance(eye, posed_bounds(inst.bounds(model), inst.state.pose))
                };
                dist(a).total_cmp(&dist(b)).then(a.index().cmp(&b.index()))
            });
        }
        stats.left_out += self.blases.prepare_deformed(
            device,
            queue,
            &limits,
            models,
            instances,
            rays,
            &deforming,
            self.capacity,
            eye,
            form,
            &mut builds,
            &mut resolved_deformed,
        );
        resolved_deformed.sort_unstable_by_key(|item| item.id.index());
        self.frame_deformed_ids.clear();
        for item in resolved_deformed.drain(..) {
            entries.set_deformed_snapshot(
                item.id.index(),
                item.snapshot_positions,
                item.snapshot_normals,
            );
            let instance = instances.slots.get(item.id).expect("a live instance");
            let model = models.get(instance.state.model).expect("a live model");
            held.push(TlasEntry {
                source: TlasSource {
                    id: item.id,
                    blas: Some(item.blas),
                    deformation: Some(item.effective_revision),
                },
                pose: instance.state.pose,
                mask: instance_mask(instance.mobility, model.ray_directional_caster),
                masked: model.ray_class == RayClass::Masked,
                deformed_rebuilt: item.rebuilt,
            });
        }
        let mut kept = keep(
            &mut held,
            self.capacity,
            |entry| entry.source.id.index(),
            |entry| {
                let instance = instances
                    .slots
                    .at(entry.source.id.index())
                    .expect("a live instance");
                let model = models
                    .slots
                    .get(instance.state.model)
                    .expect("an instance's model lives");
                distance(eye, posed_bounds(instance.ray_bounds(model), entry.pose))
            },
        );
        if displaced {
            self.has_displaced = true;
            // A displaced instance outside the TLAS needs only its portable
            // tree. Backfill refused builds from the same nearest-first order.
            let mut admitted = 0;
            held.retain_mut(|entry| {
                let id = entry.source.id;
                if admitted >= kept || id.index() >= CUSTOM_INDICES {
                    return true;
                }
                if entry.source.blas.is_none() {
                    let instance = instances.get(id).expect("a live instance");
                    let model = models.get(instance.state.model).expect("a live model");
                    let positions = instance.displaced().expect("pending displacement");
                    let Some((blas, rebuilt)) = self.blases.displaced(
                        (device, &limits),
                        (id, model, positions),
                        form,
                        &mut builds,
                    ) else {
                        stats.portable += 1;
                        stats.left_out += 1;
                        return false;
                    };
                    entry.source.blas = Some(blas);
                    entry.deformed_rebuilt = rebuilt;
                }
                admitted += 1;
                true
            });
            kept = admitted;
        }
        for entry in &held[kept..] {
            stats.left_out += 1;
            stats.portable += u32::from(entry.source.deformation.is_none());
        }
        let mut any_deformed_rebuilt = false;
        for entry in &held[..kept] {
            if entry.source.deformation.is_some() && entry.mask & MASK_DDGI != 0 {
                self.frame_deformed_ids.push(entry.source.id);
                any_deformed_rebuilt |= entry.deformed_rebuilt;
            }
        }
        self.frame_deformed_ids
            .sort_unstable_by_key(|id| id.index());
        let deformed_changed =
            any_deformed_rebuilt || self.frame_deformed_ids != self.committed_deformed_ids;
        self.prepared_deformed_ray_revision = if deformed_changed {
            self.deformed_ray_revision.wrapping_add(1)
        } else {
            self.deformed_ray_revision
        };
        self.coverage = RayCoverage {
            portable: stats.portable != 0,
            masked_in_tlas: held[..kept].iter().any(|entry| entry.masked),
        };
        self.hold(&held[..kept]);
        stats.hardware = kept as u32;
        self.frame_traced = true;
        if self.tlas_committed && builds.is_empty() {
            self.spare_builds = builds;
        } else {
            self.frame = Some(FrameWork {
                builds,
                encoded: AtomicBool::new(false),
            });
        }
        // Emptied, so that they hold no BLAS past the frame.
        traced.clear();
        deforming.clear();
        held.clear();
        (
            self.traced,
            self.deforming,
            self.resolved_deformed,
            self.held_entries,
        ) = (traced, deforming, resolved_deformed, held);
        Some(stats)
    }

    /// Grows the TLAS's capacity with the instance entries (`entries`), up
    /// to the device's limit. A TLAS the device's memory cannot hold leaves
    /// the capacity as it was.
    fn reserve(&mut self, device: &wgpu::Device, limits: &wgpu::Limits, entries: usize) {
        let capacity = entries.min(limits.max_tlas_instance_count as usize);
        if capacity > self.capacity
            && let Some(grown) = Tlas::new(device, capacity)
        {
            self.tlas = Some(grown);
            self.capacity = capacity;
            self.sources.clear();
            self.tlas_committed = false;
        }
    }

    /// A frame that does not build the structures: the work an abandoned
    /// frame chose before it is left for the next frame that builds them,
    /// which chooses it again, so nothing records it against the ray source
    /// as it is now.
    pub fn skip_frame(&mut self) {
        if std::mem::take(&mut self.has_displaced) {
            // The TLAS descriptors also retain BLAS handles. The next traced
            // frame repopulates them from the surviving model and pose caches.
            self.hold(&[]);
            self.tlas = None;
            self.tlas_committed = false;
            self.blases.release_displaced();
        }
        self.frame_traced = false;
        self.prepared_deformed_ray_revision = self.deformed_ray_revision;
        self.blases.cancel_deformed_frame();
        if let Some(mut frame) = self.frame.take() {
            for build in frame.builds.drain(..) {
                self.blases.abandon(build);
            }
            self.spare_builds = frame.builds;
        }
    }

    pub fn free_snapshots(&mut self, rays: &mut super::SceneRays) {
        self.blases.free_snapshots(rays);
    }

    #[cfg(test)]
    pub fn set_deformed_budget_override(&mut self, budget: Option<u32>) {
        self.blases.set_deformed_budget_override(budget);
    }

    /// Sets the TLAS's instances to `held`, each named by its entry's
    /// index (part of `TlasSource::id`), and clears any trailing slots.
    fn hold(&mut self, held: &[TlasEntry]) {
        let tlas = &mut self.tlas.as_mut().unwrap().raw;
        let masks = &mut self.spare_masks;
        masks.clear();
        let mut statics = 0;
        let mut added_static = false;
        for (slot, entry) in held.iter().enumerate() {
            let index = entry.source.id.index();
            if masks.len() <= index {
                masks.resize(index + 1, 0);
            }
            masks[index] = entry.mask & (MASK_STATIC | MASK_MOVING);
            if masks[index] == MASK_STATIC {
                statics += 1;
                added_static |= self.masks.get(index) != Some(&MASK_STATIC);
            }
            let transform = tlas_transform(entry.pose);
            let same_source = self.sources.get(slot) == Some(&entry.source);
            if !entry.deformed_rebuilt
                && same_source
                && tlas[slot].as_ref().is_some_and(|instance| {
                    instance.transform == transform && instance.mask == entry.mask
                })
            {
                continue;
            }
            self.tlas_committed = false;
            tlas[slot] = Some(wgpu::TlasInstance::new(
                entry.source.blas.as_ref().expect("an admitted BLAS"),
                transform,
                index as u32,
                entry.mask,
            ));
            if slot == self.sources.len() {
                self.sources.push(entry.source.clone());
            } else if !same_source {
                self.sources[slot] = entry.source.clone();
            }
        }
        for slot in held.len()..self.sources.len() {
            tlas[slot] = None;
            self.tlas_committed = false;
        }
        self.sources.truncate(held.len());
        // Each index occurs once. With no addition, only a smaller set can
        // have lost a static entry (including one displaced by a mover).
        if added_static || statics != self.held_statics {
            self.static_coverage_revision = crate::scene::next_generation();
        }
        self.held_statics = statics;
        std::mem::swap(&mut self.masks, masks);
    }

    /// Records the frame's snapshot copies and acceleration-structure builds,
    /// after its deform pass: copies each admitted deformed snapshot from
    /// `source` into `instances`, then records BLASes over `source` and the
    /// TLAS if needed, in one call.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        instances: &wgpu::Buffer,
    ) {
        let Some(frame) = &self.frame else {
            return;
        };
        for build in &frame.builds {
            if let Some(copy) = build.snapshot_copy {
                let pos_bytes = u64::from(copy.vertices)
                    * u64::from(crate::shading::deformation::DEFORMED_POSITION_WORDS)
                    * 4;
                let norm_bytes = u64::from(copy.vertices)
                    * u64::from(crate::shading::deformation::DEFORMED_NORMAL_WORDS)
                    * 4;
                if pos_bytes > 0 {
                    encoder.copy_buffer_to_buffer(
                        source,
                        u64::from(copy.src_positions) * 4,
                        instances,
                        u64::from(copy.dst_positions) * 4,
                        pos_bytes,
                    );
                }
                if norm_bytes > 0 {
                    encoder.copy_buffer_to_buffer(
                        source,
                        u64::from(copy.src_normals) * 4,
                        instances,
                        u64::from(copy.dst_normals) * 4,
                        norm_bytes,
                    );
                }
            }
        }
        let tlas = (!self.tlas_committed).then(|| &self.tlas.as_ref().unwrap().raw);
        self.with_entries(frame, source, |entries| {
            encoder.build_acceleration_structures(entries, tlas);
        });
        for build in &frame.builds {
            build.count();
        }
        if tlas.is_some() {
            crate::counters::tlas_build();
        }
        frame.encoded.store(true, Ordering::Relaxed);
    }

    /// Calls `build` with `frame`'s build entries over `source`. wgpu takes
    /// each build's geometries as a list of their own (`BlasGeometries`):
    /// those and the list of entries are kept between frames (AR-14).
    fn with_entries(
        &self,
        frame: &FrameWork,
        source: &wgpu::Buffer,
        build: impl FnOnce(&[wgpu::BlasBuildEntry<'_>]),
    ) {
        let mut encoding = self
            .encoding
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Encoding {
            entries,
            geometries,
        } = &mut *encoding;
        let mut lent: Vec<wgpu::BlasBuildEntry<'_>> = relend(std::mem::take(entries));
        lent.extend(
            frame
                .builds
                .iter()
                .map(|build| build.entry(source, relend(geometries.pop().unwrap_or_default()))),
        );
        build(&lent);
        for entry in lent.drain(..) {
            if let wgpu::BlasGeometries::TriangleGeometries(list) = entry.geometry {
                geometries.push(relend(list));
            }
        }
        *entries = relend(lent);
    }

    /// Commits a submitted frame's builds; the compacted copies queued
    /// before were submitted with it.
    pub fn finish_frame(&mut self) {
        self.blases.submitted();
        let traced = std::mem::take(&mut self.frame_traced);
        if let Some(frame) = self.frame.take() {
            if frame.encoded.into_inner() {
                let mut builds = frame.builds;
                self.blases.commit(builds.drain(..));
                self.tlas_committed = true;
                self.spare_builds = builds;
                self.deformed_ray_revision = self.prepared_deformed_ray_revision;
                std::mem::swap(
                    &mut self.committed_deformed_ids,
                    &mut self.frame_deformed_ids,
                );
                if traced {
                    self.blases.finish_traced_frame();
                }
            } else {
                let mut builds = frame.builds;
                for build in builds.drain(..) {
                    self.blases.abandon(build);
                }
                self.spare_builds = builds;
                self.prepared_deformed_ray_revision = self.deformed_ray_revision;
                self.blases.cancel_deformed_frame();
            }
        } else if traced {
            self.deformed_ray_revision = self.prepared_deformed_ray_revision;
            std::mem::swap(
                &mut self.committed_deformed_ids,
                &mut self.frame_deformed_ids,
            );
            self.blases.finish_traced_frame();
        }
    }

    pub fn deformed_ray_revision(&self) -> u64 {
        if self.frame_traced {
            self.prepared_deformed_ray_revision
        } else {
            self.deformed_ray_revision
        }
    }

    pub fn coverage(&self) -> RayCoverage {
        self.coverage
    }

    /// The TLAS, which a tracing pass binds, and its generation, which
    /// changes whenever it is replaced.
    pub fn tlas(&self) -> &Tlas {
        self.tlas.as_ref().expect("prepared TLAS")
    }

    /// Revision of the static entries held after the budget and capacity cut.
    pub fn static_coverage_revision(&self) -> u64 {
        self.static_coverage_revision
    }

    /// Whether the last prepared frame's TLAS holds the instance whose
    /// entry is at `index`.
    pub fn holds(&self, index: usize) -> bool {
        self.masks.get(index).is_some_and(|&mask| mask != 0)
    }

    #[cfg(test)]
    pub fn admitted_blas(&self) -> Option<&wgpu::Blas> {
        self.sources.first().and_then(|entry| entry.blas.as_ref())
    }

    /// The BLASes it holds and their triangles.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn held(&self) -> (u64, u64) {
        self.blases.held()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(test)]
mod pure_tests {
    use super::{CUSTOM_INDICES, keep, tlas_transform};
    use glam::{EulerRot, Mat4, Quat, Vec3, Vec4};
    use wasm_bindgen_test::wasm_bindgen_test;

    // Plausible defect: the pose given to the TLAS transposed or in column
    // order, which places every instance's geometry wrongly for every ray.
    // The oracle is glam's transform of points by the pose: the 3×4
    // row-major rows wgpu documents for `TlasInstance::transform`, applied
    // as an affine transform, must place them alike.
    #[wasm_bindgen_test(unsupported = test)]
    fn tlas_transforms_place_points_as_their_poses_do() {
        let pose = Mat4::from_scale_rotation_translation(
            Vec3::new(2., -1., 0.5),
            Quat::from_euler(EulerRot::YXZ, 0.7, -0.3, 1.9),
            Vec3::new(3., -7., 11.),
        );
        let rows = tlas_transform(pose);
        let row = |r: usize| Vec4::from_slice(&rows[r * 4..r * 4 + 4]);
        for point in [Vec3::ZERO, Vec3::X, Vec3::new(-2., 5., 0.25)] {
            let p = point.extend(1.);
            let placed = Vec3::new(row(0).dot(p), row(1).dot(p), row(2).dot(p));
            let expected = pose.transform_point3(point);
            assert!(
                placed.distance(expected) < 1e-5,
                "{point}: {placed} against {expected}"
            );
        }
    }

    // Plausible defects: an instance past the 24-bit custom index kept,
    // which makes wgpu refuse the whole TLAS build; the nearest instances
    // left out instead of the farthest where the device holds fewer; or
    // more kept than the TLAS holds. The oracle is the architecture's rule
    // over entries whose index and distance the test chose.
    #[wasm_bindgen_test(unsupported = test)]
    fn the_tlas_keeps_the_nearest_named_instances() {
        let entries = [
            (5, 9.),
            (CUSTOM_INDICES, 0.),
            (1, 3.),
            (CUSTOM_INDICES + 7, 1.),
            (2, 1.),
            (9, 4.),
        ];
        let kept = |capacity: usize| {
            let mut entries = entries;
            let count = keep(&mut entries, capacity, |e| e.0, |e| e.1);
            let mut kept: Vec<usize> = entries[..count].iter().map(|e| e.0).collect();
            kept.sort_unstable();
            kept
        };
        assert_eq!(kept(10), [1, 2, 5, 9]);
        assert_eq!(kept(4), [1, 2, 5, 9]);
        assert_eq!(kept(2), [1, 2]);
        assert_eq!(kept(3), [1, 2, 9]);
    }
}
