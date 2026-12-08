//! BLASes (the architecture's Hardware ray tracing, *Structures*): one for
//! each model that does not deform and whose class the form traces
//! (`RayClass::traced`), one geometry per mesh over the packed vertices'
//! positions and the mesh's indices where they lie in the ray source,
//! every geometry opaque but, under the candidate form, a masked mesh's, as
//! Bevy b56fc29 builds one per mesh from its mesh allocator's slices
//! (`crates/bevy_solari/src/scene/blas.rs` 55–102, 144–171) and Wicked
//! Engine one per mesh LOD (`wiScene_Components.cpp`,
//! `CreateRaytracingRenderData`); and one for each deforming instance over
//! its deformed positions, built whole again after each deform. A model's
//! BLAS is pending until a frame that builds the structures, which builds
//! the pending ones nearest the camera first under Bevy's budget of
//! vertices (`MOST_VERTICES_PER_FRAME`), the first always, and a replaced
//! or re-pended model's outside it; a built one is then compacted through
//! Bevy's queue under the same budget (`blas.rs` 104–142), and the TLAS
//! keeps the built one until the GPU has finished the compacted copy
//! (`compact`). A BLAS is built for its geometry and its geometries'
//! opacity under the form in effect,
//! so a material edit that moves a mesh between masked and not re-pends a
//! model's under the candidate form, and a deforming instance's is made
//! again for the opacity of the form in effect, as Wicked Engine rebuilds a
//! BLAS whose materials' opacity changed (`wiScene.cpp` 4232–4247).
use super::{allocated, distance};
use crate::content::identity::{Identity, InstanceId, ModelId};
use crate::scene::instances::{Instance, Instances};
use crate::scene::models::{Model, Models};
use crate::scene::ray_class::RayClass;
use crate::scene::static_edits::posed_bounds;
use crate::shading::RayQueryForm;
use crate::shading::deformation::DEFORMED_POSITION_WORDS;
pub(super) use build::BlasBuild;
use build::{
    BuildLists, Built, GeometryStart, built_non_opaque, create, fits, model_build, non_opaque,
    sizes,
};
use glam::Vec3;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Bevy's `MAX_COMPACTION_VERTICES_PER_FRAME` (`blas.rs` 19–21), which
/// serves the builds too: once a frame has built, or compacted, this many
/// vertices' worth of models, it builds, or compacts, no further one, so
/// the first is always taken whatever its size. A game that turns hardware
/// ray tracing on, or installs a world, ramps its structures in over a few
/// frames, an RD-2 improvement on Bevy, which builds every mesh in the frame
/// it arrives.
pub(super) const MOST_VERTICES_PER_FRAME: u32 = 400_000;

/// A model's BLAS, for its geometry `geometry` (`Model::geometry`).
enum ModelBlas {
    /// Built with the geometries `non_opaque` names not opaque.
    Built {
        blas: wgpu::Blas,
        geometry: u64,
        non_opaque: Vec<bool>,
        #[cfg(any(test, feature = "diagnostics"))]
        triangles: u64,
    },
    /// The device could not hold it: its limits or its memory.
    LeftOut { geometry: u64 },
}

impl ModelBlas {
    /// Whether it is `model`'s as `form` builds it: of its geometry and,
    /// built, its geometries' opacity. The device's limits do not depend on
    /// the opacity.
    fn current(&self, model: &Model, form: RayQueryForm) -> bool {
        match self {
            Self::Built {
                geometry,
                non_opaque: built,
                ..
            } => *geometry == model.geometry && built.iter().copied().eq(non_opaque(model, form)),
            Self::LeftOut { geometry } => *geometry == model.geometry,
        }
    }
}

/// The model BLASes, by their model's slot, so that a frame finds each
/// traced instance's without hashing (AR-13).
#[derive(Default)]
struct ModelBlases(Vec<Option<(ModelId, ModelBlas)>>);

impl ModelBlases {
    fn get(&self, id: &ModelId) -> Option<&ModelBlas> {
        match self.0.get(id.index()) {
            Some(Some((held, blas))) if held == id => Some(blas),
            _ => None,
        }
    }

    fn get_mut(&mut self, id: &ModelId) -> Option<&mut ModelBlas> {
        match self.0.get_mut(id.index()) {
            Some(Some((held, blas))) if held == id => Some(blas),
            _ => None,
        }
    }

    fn insert(&mut self, id: ModelId, blas: ModelBlas) {
        if self.0.len() <= id.index() {
            self.0.resize_with(id.index() + 1, || None);
        }
        self.0[id.index()] = Some((id, blas));
    }

    fn retain(&mut self, mut keep: impl FnMut(&ModelId, &mut ModelBlas) -> bool) {
        for slot in &mut self.0 {
            if let Some((id, blas)) = slot
                && !keep(id, blas)
            {
                *slot = None;
            }
        }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn values(&self) -> impl Iterator<Item = &ModelBlas> {
        self.0.iter().flatten().map(|(_, blas)| blas)
    }
}

/// A deforming instance's BLAS, for its model's geometry `geometry`, as of
/// its deformation `revision` (`InstanceDeformation::revision`), built with
/// the geometries `non_opaque` names not opaque.
enum DeformedBlas {
    Built {
        blas: wgpu::Blas,
        geometry: u64,
        revision: u64,
        non_opaque: Vec<bool>,
        #[cfg(any(test, feature = "diagnostics"))]
        triangles: u64,
    },
    LeftOut {
        geometry: u64,
    },
}

/// A built model BLAS waiting to be compacted (Bevy's queue entry): its
/// model's current BLAS, since committing a model's BLAS drops the queue's
/// older entries for it. A re-pend keeps the model's geometry, and wgpu
/// refuses to prepare one BLAS's compaction twice.
struct Compaction {
    model: ModelId,
    vertices: u32,
    stage: CompactionStage,
}

/// Where a queued compaction is.
enum CompactionStage {
    /// Waiting for its compacted size, its compaction prepared or not.
    Sizing { started: bool },
    /// Its compacted copy queued: whether a submission since holds the
    /// copy (`Blases::submitted`), and, once one does, whether the GPU has
    /// finished it.
    Copying {
        compacted: wgpu::Blas,
        submitted: bool,
        done: Option<Arc<AtomicBool>>,
    },
}

/// A model whose BLAS is pending: its distance from the camera (its
/// instances' nearest), its vertices, and whether it was replaced, so that
/// it has a BLAS of its old geometry.
#[derive(Clone, Copy)]
struct Pending {
    id: ModelId,
    nearest: f32,
    vertices: u32,
    replaced: bool,
}

/// The pending models a frame builds: every replaced one, outside the
/// budget, so an edited chunk never leaves the TLAS; then the others nearest
/// the camera first while the frame has built fewer than
/// `MOST_VERTICES_PER_FRAME` vertices of them, so the first is always taken.
/// Equally near models go by index, so every run chooses alike.
fn admit(mut pending: Vec<Pending>) -> Vec<ModelId> {
    pending.sort_by(|a, b| {
        b.replaced
            .cmp(&a.replaced)
            .then(a.nearest.total_cmp(&b.nearest))
            .then(a.id.index().cmp(&b.id.index()))
    });
    let mut vertices = 0u32;
    let mut admitted = Vec::new();
    for pending in pending {
        if !pending.replaced {
            if vertices >= MOST_VERTICES_PER_FRAME {
                break;
            }
            vertices = vertices.saturating_add(pending.vertices);
        }
        admitted.push(pending.id);
    }
    admitted
}

/// The BLASes of a scene's models and deforming instances.
#[derive(Default)]
pub(super) struct Blases {
    models: ModelBlases,
    deformed: HashMap<InstanceId, DeformedBlas>,
    compaction: VecDeque<Compaction>,
    /// The model BLASes the frame being prepared builds.
    building: HashMap<ModelId, wgpu::Blas>,
    /// Built or abandoned builds' lists, emptied, for later builds to fill,
    /// so that rebuilding deforming instances allocates nothing (AR-14).
    spare_lists: Vec<BuildLists>,
}

impl Blases {
    /// Drops the BLASes of removed models and instances, of models whose
    /// class `form` no longer traces (`RayClass::traced`) and of instances
    /// whose model rays pass through.
    pub fn forget_removed(&mut self, models: &Models, instances: &Instances, form: RayQueryForm) {
        self.models.retain(|&id, _| {
            models
                .slots
                .get(id)
                .is_some_and(|model| model.ray_class.traced(form) && model.deformation.is_none())
        });
        self.deformed.retain(|&id, _| {
            instances.slots.get(id).is_some_and(|instance| {
                instance.deformation.is_some()
                    && models
                        .slots
                        .get(instance.state.model)
                        .is_some_and(|model| model.ray_class != RayClass::None)
            })
        });
        self.building.clear();
    }

    /// Bevy's compaction (`blas.rs` 104–142): each built model BLAS in the
    /// queue is prepared for compaction once, and compacted through `queue`
    /// once ready, until the frame has compacted the budget's vertices or
    /// looked at every queued BLAS once. A BLAS the device's memory cannot
    /// hold compacted stays as it was built.
    ///
    /// Changed: the TLAS takes a compacted BLAS at the first build after
    /// the GPU has finished its copy, where Bevy's takes it at the next. wgpu
    /// 30 records the copy (`Queue::compact_blas`) in the queue's own
    /// command buffer, and the TLAS's build and the rays that traverse it
    /// reach a BLAS only through the TLAS's instances, which Metal does not
    /// order against the copy: wgpu-hal's Metal backend places no
    /// acceleration-structure barrier and makes the instances' BLASes
    /// resident through a residency set, which tracks no hazards (Apple,
    /// `MTLResidencySet`). Under load a frame's rays then crossed a BLAS
    /// still being written and met nothing (#790). Its built BLAS, which the
    /// copy only reads, serves until then; whether a copy is done is learnt
    /// from `Queue::on_submitted_work_done`, asked after a submission that
    /// holds the copy.
    pub fn compact(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let models = &mut self.models;
        self.compaction.retain_mut(|entry| {
            let CompactionStage::Copying {
                compacted,
                submitted,
                done,
            } = &mut entry.stage
            else {
                return true;
            };
            let Some(ModelBlas::Built { blas, .. }) = models.get_mut(&entry.model) else {
                return false;
            };
            if done
                .as_ref()
                .is_some_and(|done| done.load(Ordering::Acquire))
            {
                *blas = compacted.clone();
                return false;
            }
            if *submitted && done.is_none() {
                let flag = Arc::new(AtomicBool::new(false));
                let finished = flag.clone();
                queue.on_submitted_work_done(move || finished.store(true, Ordering::Release));
                *done = Some(flag);
            }
            true
        });
        let queued = self.compaction.len();
        let mut looked = 0;
        let mut vertices = 0;
        while !self.compaction.is_empty() && vertices < MOST_VERTICES_PER_FRAME && looked < queued {
            looked += 1;
            let mut next = self.compaction.pop_front().expect("a queued BLAS");
            let CompactionStage::Sizing { started } = next.stage else {
                self.compaction.push_back(next);
                continue;
            };
            let Some(ModelBlas::Built { blas, .. }) = self.models.get(&next.model) else {
                continue;
            };
            if !started {
                blas.prepare_compaction_async(|_| {});
            }
            if blas.ready_for_compaction() {
                if let Some(compacted) = allocated(device, || queue.compact_blas(blas)) {
                    crate::counters::blas_compaction(next.vertices);
                    vertices += next.vertices;
                    next.stage = CompactionStage::Copying {
                        compacted,
                        submitted: false,
                        done: None,
                    };
                    self.compaction.push_back(next);
                }
                continue;
            }
            next.stage = CompactionStage::Sizing { started: true };
            self.compaction.push_back(next);
        }
    }

    /// The caller submitted the queue's work so far: every compacted copy
    /// queued before is in a submission.
    pub fn submitted(&mut self) {
        for entry in &mut self.compaction {
            if let CompactionStage::Copying { submitted, .. } = &mut entry.stage {
                *submitted = true;
            }
        }
    }

    /// The model BLASes the frame builds under `form`, into `builds`, of
    /// the models of the instances `traced` whose BLAS is pending
    /// (`admit`): never built, or built for another geometry or opacity,
    /// which re-pends it. A model the device cannot hold is left out.
    pub fn choose_models(
        &mut self,
        device: &wgpu::Device,
        limits: &wgpu::Limits,
        (models, instances): (&Models, &Instances),
        traced: &[InstanceId],
        (eye, form): (Vec3, RayQueryForm),
        builds: &mut Vec<BlasBuild>,
    ) {
        let mut pending: HashMap<ModelId, Pending> = HashMap::new();
        for &id in traced {
            let instance = instances.slots.get(id).expect("a live instance");
            let model_id = instance.state.model;
            let model = models
                .slots
                .get(model_id)
                .expect("an instance's model lives");
            let built = self.models.get(&model_id);
            if built.is_some_and(|blas| blas.current(model, form)) {
                continue;
            }
            let nearest = distance(eye, posed_bounds(model.bounds, instance.state.pose));
            pending
                .entry(model_id)
                .and_modify(|pending| pending.nearest = pending.nearest.min(nearest))
                .or_insert(Pending {
                    id: model_id,
                    nearest,
                    vertices: model.ray_meshes.iter().map(|mesh| mesh.vertex_count).sum(),
                    // A model left out goes back under the budget; a
                    // replaced or re-pended one is built outside it.
                    replaced: matches!(built, Some(ModelBlas::Built { .. })),
                });
        }
        // None in a frame with no model pending: nothing here allocates.
        let mut held = Vec::with_capacity(pending.len());
        for pending in pending.into_values() {
            let model = models.slots.get(pending.id).expect("a pending model lives");
            if fits(&model.ray_meshes, limits) {
                held.push(pending);
            } else {
                self.leave_out(pending.id, model);
            }
        }
        for id in admit(held) {
            let model = models.slots.get(id).expect("a pending model lives");
            let lists = self.spare_lists.pop().unwrap_or_default();
            match model_build(device, id, model, form, lists) {
                Some(build) => {
                    self.building.insert(id, build.blas.clone());
                    builds.push(build);
                }
                None => self.leave_out(id, model),
            }
        }
    }

    /// Leaves model `id`'s current geometry out of the TLAS.
    fn leave_out(&mut self, id: ModelId, model: &Model) {
        self.models.insert(
            id,
            ModelBlas::LeftOut {
                geometry: model.geometry,
            },
        );
    }

    /// The BLAS of model `id`'s current geometry as `form` builds it, built
    /// or building this frame.
    pub fn model(&self, models: &Models, id: ModelId, form: RayQueryForm) -> Option<&wgpu::Blas> {
        // A frame that builds no model hashes nothing.
        if !self.building.is_empty()
            && let Some(blas) = self.building.get(&id)
        {
            return Some(blas);
        }
        let model = models.slots.get(id).expect("a live model");
        match self.models.get(&id) {
            Some(built @ ModelBlas::Built { blas, .. }) if built.current(model, form) => Some(blas),
            _ => None,
        }
    }

    /// Whether the device could not hold model `id`'s current geometry.
    pub fn left_out(&self, models: &Models, id: ModelId) -> bool {
        let geometry = models.slots.get(id).expect("a live model").geometry;
        matches!(self.models.get(&id), Some(ModelBlas::LeftOut { geometry: g }) if *g == geometry)
    }

    /// The BLAS of deforming instance `id` as the frame deforms it under
    /// `form`, adding its build to `builds` when its deformation changed
    /// since it was built: whole, with `PREFER_FAST_BUILD`, outside the
    /// budget, as Wicked Engine rebuilds its skinned meshes' BLASes every
    /// frame (`wiScene.cpp` 4246–4252); a new BLAS where its geometries'
    /// opacity changed, which a BLAS's build cannot. None when the device
    /// cannot hold it.
    pub fn deformed(
        &mut self,
        device: &wgpu::Device,
        limits: &wgpu::Limits,
        models: &Models,
        (id, instance): (InstanceId, &Instance),
        (builds, form): (&mut Vec<BlasBuild>, RayQueryForm),
    ) -> Option<wgpu::Blas> {
        let model = models
            .slots
            .get(instance.state.model)
            .expect("an instance's model lives");
        let deformation = instance.deformation.as_ref().expect("a deforming instance");
        let blas = match self.deformed.get(&id) {
            Some(DeformedBlas::LeftOut { geometry }) if *geometry == model.geometry => {
                return None;
            }
            Some(DeformedBlas::Built {
                blas,
                geometry,
                revision,
                non_opaque: built,
                ..
            }) if *geometry == model.geometry
                && built.iter().copied().eq(non_opaque(model, form)) =>
            {
                if *revision == deformation.revision {
                    return Some(blas.clone());
                }
                let blas = blas.clone();
                let mut lists = self.spare_lists.pop().unwrap_or_default();
                lists
                    .0
                    .extend(sizes(&model.ray_meshes, non_opaque(model, form)));
                (blas, lists)
            }
            _ => {
                let mut lists = self.spare_lists.pop().unwrap_or_default();
                lists
                    .0
                    .extend(sizes(&model.ray_meshes, non_opaque(model, form)));
                let created = fits(&model.ray_meshes, limits)
                    .then(|| {
                        create(
                            device,
                            "scene deformed BLAS",
                            &lists.0,
                            wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
                        )
                    })
                    .flatten();
                let Some(blas) = created else {
                    self.recycle(lists);
                    self.deformed.insert(
                        id,
                        DeformedBlas::LeftOut {
                            geometry: model.geometry,
                        },
                    );
                    return None;
                };
                (blas, lists)
            }
        };
        let (blas, (sizes, mut starts)) = blas;
        let rig = model.deformation.as_ref().expect("a deforming model");
        starts.extend(model.ray_meshes.iter().enumerate().map(|(mesh, words)| {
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
        builds.push(BlasBuild {
            built: Built::Deformed {
                id,
                geometry: model.geometry,
                revision: deformation.revision,
            },
            blas: blas.clone(),
            sizes,
            starts,
            stride: u64::from(DEFORMED_POSITION_WORDS) * 4,
        });
        Some(blas)
    }

    /// Keeps a build's emptied lists for a later build to fill.
    fn recycle(&mut self, (mut sizes, mut starts): BuildLists) {
        sizes.clear();
        starts.clear();
        self.spare_lists.push((sizes, starts));
    }

    /// Keeps the lists of a build never committed, its frame abandoned.
    pub fn abandon(&mut self, build: BlasBuild) {
        self.recycle(build.into_lists());
    }

    /// Commits a submitted frame's `builds`: each model's BLAS is built and
    /// queued for compaction, each deforming instance's built as of its
    /// deformation.
    pub fn commit(&mut self, builds: impl Iterator<Item = BlasBuild>) {
        for build in builds {
            #[cfg(any(test, feature = "diagnostics"))]
            let triangles = build
                .sizes
                .iter()
                .map(|size| u64::from(size.index_count.unwrap_or(0) / 3))
                .sum();
            let BlasBuild {
                built,
                blas,
                sizes,
                starts,
                ..
            } = build;
            match built {
                Built::Model {
                    id,
                    geometry,
                    vertices,
                } => {
                    self.models.insert(
                        id,
                        ModelBlas::Built {
                            blas,
                            geometry,
                            non_opaque: built_non_opaque(&sizes).collect(),
                            #[cfg(any(test, feature = "diagnostics"))]
                            triangles,
                        },
                    );
                    self.compaction.retain(|queued| queued.model != id);
                    self.compaction.push_back(Compaction {
                        model: id,
                        vertices,
                        stage: CompactionStage::Sizing { started: false },
                    });
                }
                Built::Deformed {
                    id,
                    geometry,
                    revision,
                } => {
                    // A rebuilt BLAS is updated in place, its opacity
                    // list refilled.
                    if let Some(DeformedBlas::Built {
                        blas: held,
                        geometry: held_geometry,
                        revision: held_revision,
                        non_opaque,
                        #[cfg(any(test, feature = "diagnostics"))]
                            triangles: held_triangles,
                    }) = self.deformed.get_mut(&id)
                    {
                        (*held, *held_geometry, *held_revision) = (blas, geometry, revision);
                        non_opaque.clear();
                        non_opaque.extend(built_non_opaque(&sizes));
                        #[cfg(any(test, feature = "diagnostics"))]
                        {
                            *held_triangles = triangles;
                        }
                    } else {
                        self.deformed.insert(
                            id,
                            DeformedBlas::Built {
                                blas,
                                geometry,
                                revision,
                                non_opaque: built_non_opaque(&sizes).collect(),
                                #[cfg(any(test, feature = "diagnostics"))]
                                triangles,
                            },
                        );
                    }
                }
            }
            self.recycle((sizes, starts));
        }
        self.building.clear();
    }

    /// The BLASes it holds and their triangles.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn held(&self) -> (u64, u64) {
        let models = self.models.values().filter_map(|blas| match blas {
            ModelBlas::Built { triangles, .. } => Some(*triangles),
            ModelBlas::LeftOut { .. } => None,
        });
        let deformed = self.deformed.values().filter_map(|blas| match blas {
            DeformedBlas::Built { triangles, .. } => Some(*triangles),
            DeformedBlas::LeftOut { .. } => None,
        });
        models
            .chain(deformed)
            .fold((0, 0), |(count, sum), triangles| {
                (count + 1, sum + triangles)
            })
    }
}

mod build;

#[cfg(test)]
mod tests {
    use super::{MOST_VERTICES_PER_FRAME, Pending, admit};
    use crate::content::identity::{Identity, ModelId};
    use wasm_bindgen_test::wasm_bindgen_test;

    fn pending(index: usize, nearest: f32, vertices: u32, replaced: bool) -> Pending {
        Pending {
            id: ModelId::issue(index, 1),
            nearest,
            vertices,
            replaced,
        }
    }

    // Plausible defects: pending models built farthest first; a first
    // model larger than the budget never taken, so its instances stay off
    // the TLAS for good; the budget ignored, so a world installed at once
    // builds in one frame; or a replaced model held back by the budget, so
    // an edited chunk drops out of a frame's rays. The oracle is the
    // architecture's rule over Bevy's budget loop (`blas.rs` 112–141),
    // which takes a model while the frame has built fewer vertices than the
    // budget.
    #[wasm_bindgen_test(unsupported = test)]
    fn pending_models_are_built_nearest_first_under_the_budget() {
        let budget = MOST_VERTICES_PER_FRAME;
        let ids = |admitted: Vec<ModelId>| -> Vec<usize> {
            admitted.into_iter().map(Identity::index).collect()
        };
        // The first is taken whatever its size.
        assert_eq!(ids(admit(vec![pending(0, 10., budget * 5, false)])), [0]);
        let fresh = [
            pending(1, 30., budget / 4, false),
            pending(2, 10., budget / 4 * 3, false),
            pending(3, 20., budget / 8, false),
            pending(4, 40., budget / 40, false),
        ];
        // Three quarters of the budget, then seven eighths, then past it,
        // after which none is taken.
        assert_eq!(ids(admit(fresh.to_vec())), [2, 3, 1]);
        // A replaced model is taken whatever the budget, and spends none.
        let mut edited = fresh.to_vec();
        edited.push(pending(5, 90., budget * 2, true));
        assert_eq!(ids(admit(edited)), [5, 2, 3, 1]);
    }
}
