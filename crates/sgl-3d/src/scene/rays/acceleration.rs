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
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) use blas::MOST_VERTICES_PER_FRAME;

use blas::{BlasBuild, Blases};

/// Mobility bits, selected as the portable path selects its instance BVHs.
pub(crate) const MASK_STATIC: u8 = 1;
pub(crate) const MASK_MOVING: u8 = 2;

/// Wicked's purpose masks (2ff1d9e, wiRenderer.h 38–40), preserving
/// mobility within each purpose. Any overlap admits an instance, so
/// directional rays select only the second pair (scene_hardware_trace).
fn instance_mask(mobility: Mobility, directional_caster: bool) -> u8 {
    let kind = match mobility {
        Mobility::Static => MASK_STATIC,
        Mobility::Moving => MASK_MOVING,
    };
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
    blas: wgpu::Blas,
    deformation: Option<u64>,
}

struct TlasEntry {
    source: TlasSource,
    pose: Mat4,
    mask: u8,
    masked: bool,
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
    tlas: wgpu::Tlas,
    /// Changes whenever `tlas` is replaced, so that a tracing pass's cached
    /// group binds the TLAS it holds (`CachedGroup::get_from`).
    tlas_generation: u64,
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
    frame: Option<FrameWork>,
    /// What `prepare` gathers, kept between frames so that it allocates
    /// nothing once they have grown (AR-14), and emptied after each: the
    /// traced and the deforming instances, and the instances the TLAS may
    /// hold.
    traced: Vec<InstanceId>,
    deforming: Vec<InstanceId>,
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
/// is popped. Only a device that traces rays in hardware creates
/// acceleration structures, and no browser does, so the scope's future is
/// ready at once.
fn allocated<T>(device: &wgpu::Device, create: impl FnOnce() -> T) -> Option<T> {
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

/// A TLAS of `capacity` instances, at least one, so wgpu builds it even
/// when it holds none (wgpu-core 30 sizes its scratch from the capacity,
/// `device/ray_tracing.rs` 242–255, and skips only a build with nothing at
/// all to build, `command/ray_tracing.rs` 303–308). Bevy's flags
/// (`binder.rs` 74–81): `PREFER_FAST_BUILD`, Wicked Engine's for a TLAS it
/// rebuilds every frame (4323a33c `wiScene.cpp` 487), built no faster on
/// Metal at 4,000 instances, and at 30,000 saved 5.6 ms a frame's build
/// for 4 ms more on each million rays (D-122).
fn tlas(device: &wgpu::Device, capacity: usize) -> Option<wgpu::Tlas> {
    allocated(device, || {
        device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("scene TLAS"),
            max_instances: capacity as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        })
    })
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
            tlas: tlas(device, 1)?,
            tlas_generation: crate::scene::next_generation(),
            capacity: 1,
            sources: Vec::new(),
            tlas_committed: false,
            coverage: RayCoverage::default(),
            masks: Vec::new(),
            spare_masks: Vec::new(),
            held_statics: 0,
            static_coverage_revision: crate::scene::next_generation(),
            frame: None,
            traced: Vec::new(),
            deforming: Vec::new(),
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
        (models, instances): (&Models, &Instances),
        (entries, eye, form): (&mut super::instances::RayInstances, Vec3, RayQueryForm),
    ) -> RayTracingStats {
        let limits = device.limits();
        // The last frame's builds' list, emptied, for this frame's.
        let mut builds = match self.frame.take() {
            Some(frame) => frame.builds,
            None => std::mem::take(&mut self.spare_builds),
        };
        for build in builds.drain(..) {
            self.blases.abandon(build);
        }
        self.blases.forget_removed(models, instances, form);
        self.blases.compact(device, queue);
        let mut stats = RayTracingStats::default();
        // The capture-visible instances rays stop at, by what holds them.
        let (mut traced, mut deforming, mut held) = (
            std::mem::take(&mut self.traced),
            std::mem::take(&mut self.deforming),
            std::mem::take(&mut self.held_entries),
        );
        for (id, instance) in instances.slots.iter() {
            let model = models
                .slots
                .get(instance.state.model)
                .expect("an instance's model lives");
            if !instance.state.capture_visible || model.ray_class == RayClass::None {
                continue;
            }
            entries.set_geometry_map(id.index(), model.geometry_map());
            if instance.deformation.is_some() {
                deforming.push(id);
            } else if model.ray_class.traced(form) {
                traced.push(id);
            } else {
                // A predicate instance (the baseline form).
                stats.portable += 1;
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
                    blas: blas.clone(),
                    deformation: None,
                },
                pose: instance.state.pose,
                mask: instance_mask(instance.mobility, model.ray_directional_caster),
                masked: model.ray_class == RayClass::Masked,
            });
        }
        for &id in &deforming {
            let instance = instances.slots.get(id).expect("a live instance");
            let Some(blas) =
                self.blases
                    .deformed(device, &limits, models, (id, instance), (&mut builds, form))
            else {
                stats.left_out += 1;
                continue;
            };
            let model = models.get(instance.state.model).expect("a live model");
            held.push(TlasEntry {
                source: TlasSource {
                    id,
                    blas,
                    deformation: instance.deformation.as_ref().map(|d| d.revision),
                },
                pose: instance.state.pose,
                mask: instance_mask(Mobility::Moving, model.ray_directional_caster),
                masked: model.ray_class == RayClass::Masked,
            });
        }
        self.reserve(device, &limits, entries.capacity());
        let kept = keep(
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
                distance(eye, posed_bounds(instance.bounds(model), entry.pose))
            },
        );
        for entry in &held[kept..] {
            stats.left_out += 1;
            stats.portable += u32::from(entry.source.deformation.is_none());
        }
        self.coverage = RayCoverage {
            portable: stats.portable != 0,
            masked_in_tlas: held[..kept].iter().any(|entry| entry.masked),
        };
        self.hold(&held[..kept]);
        stats.hardware = kept as u32;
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
        (self.traced, self.deforming, self.held_entries) = (traced, deforming, held);
        stats
    }

    /// Grows the TLAS's capacity with the instance entries (`entries`), up
    /// to the device's limit. A TLAS the device's memory cannot hold leaves
    /// the capacity as it was.
    fn reserve(&mut self, device: &wgpu::Device, limits: &wgpu::Limits, entries: usize) {
        let capacity = entries.min(limits.max_tlas_instance_count as usize);
        if capacity > self.capacity
            && let Some(grown) = tlas(device, capacity)
        {
            self.tlas = grown;
            self.tlas_generation = crate::scene::next_generation();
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
        if let Some(mut frame) = self.frame.take() {
            frame.builds.clear();
            self.spare_builds = frame.builds;
        }
    }

    /// Sets the TLAS's instances to `held`, each named by its entry's
    /// index (part of `TlasSource::id`), and clears any trailing slots.
    fn hold(&mut self, held: &[TlasEntry]) {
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
            if same_source
                && self.tlas[slot].as_ref().is_some_and(|instance| {
                    instance.transform == transform && instance.mask == entry.mask
                })
            {
                continue;
            }
            self.tlas_committed = false;
            self.tlas[slot] = Some(wgpu::TlasInstance::new(
                &entry.source.blas,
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
            self.tlas[slot] = None;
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

    /// Records the frame's builds, after its deform pass: its BLASes over
    /// `source`, the ray source, then the TLAS if needed, in one call.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Buffer) {
        let Some(frame) = &self.frame else {
            return;
        };
        let tlas = (!self.tlas_committed).then_some(&self.tlas);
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
        if let Some(frame) = self.frame.take()
            && frame.encoded.into_inner()
        {
            let mut builds = frame.builds;
            self.blases.commit(builds.drain(..));
            self.tlas_committed = true;
            self.spare_builds = builds;
        }
    }

    pub fn coverage(&self) -> RayCoverage {
        self.coverage
    }

    /// The TLAS, which a tracing pass binds, and its generation, which
    /// changes whenever it is replaced.
    pub fn tlas(&self) -> (&wgpu::Tlas, u64) {
        (&self.tlas, self.tlas_generation)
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
