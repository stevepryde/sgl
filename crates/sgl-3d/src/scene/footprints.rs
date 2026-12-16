//! Instance footprints (the register's M-23): where a live instance changed
//! by an edit no motion vector describes stands, which every view whose frame
//! has the temporal masks marks in its transparency and composition mask until
//! a frame begun after the edit is finished (`view::footprints`,
//! `stages::transparent::footprints`). Departures keep only
//! the bounds to mark, never the old geometry (D-217). A change footprints
//! cannot mark raises the view-wide
//! signal instead (M-9): one past their cap, or one of an instance drawn with
//! a shader that displaces its vertices and is not marked every frame.
use super::Scene;
use super::instances::Instance;
use super::materials::Material;
use crate::content::identity::{InstanceId, MaterialId, ModelId};
use glam::{Mat4, Vec3};

/// The most footprint draws pending at once, one for each marked mesh of each
/// stand, which bounds the draws in a view that sees them all. A change that
/// would pass it raises the view-wide signal.
pub(crate) const MAX_FOOTPRINT_DRAWS: usize = 1024;
/// The most triangles the pending footprints draw at their base level in a
/// view that sees them all, which bounds the marking pass's vertex work: a
/// pass drawing 1.3 million took 0.17 ms on an Apple M-series GPU at
/// 1280x720 (#892). A change that would pass it raises the view-wide
/// signal.
pub(crate) const MAX_FOOTPRINT_TRIANGLES: u64 = 1 << 21;

/// A changed live instance, marked where it stands from its object record, and
/// the triangles its model's marked meshes had when it was made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stand {
    pub id: InstanceId,
    draws: usize,
    triangles: u64,
}

/// The geometry the camera could see at a particular submission. A later
/// edit can change even a static mesh's bounds, group or opacity.
#[derive(Clone, Copy, PartialEq)]
struct Coverage {
    mesh: usize,
    material: MaterialId,
    bounds: [Vec3; 2],
    group: u32,
    plain_alpha: bool,
}

/// Reuse one allocation. The finished frame occupies the prefix, a changed
/// frame being rendered the tail. Rigid movement changes only the pose.
#[derive(Default)]
pub(super) struct CoverageHistory {
    meshes: Vec<Coverage>,
    finished: usize,
    pending: bool,
    /// Discrete scene edits need bounds. A continuous deformation
    /// refreshes bounds too but keeps its previous triangles.
    edit_pending: bool,
    pub(super) edited: bool,
    pub dirty: bool,
}

impl CoverageHistory {
    /// Allocate on the edit. Keep room for both the finished frame and
    /// its replacement, even if an earlier model had more meshes.
    fn changed(&mut self, count: usize) {
        let capacity = self.meshes.len().max(count) + count;
        self.meshes.reserve_exact(capacity - self.meshes.len());
        self.dirty = true;
        self.edit_pending = true;
    }

    fn prepare(&mut self, meshes: impl Iterator<Item = Coverage>) {
        self.meshes.truncate(self.finished);
        self.meshes.extend(meshes);
        self.pending = true;
        self.edited |= std::mem::take(&mut self.edit_pending);
        self.dirty = false;
    }

    pub(super) fn finish(&mut self) {
        if self.pending {
            self.meshes.drain(..self.finished);
            self.finished = self.meshes.len();
            self.pending = false;
            self.edited = false;
        }
    }

    pub(super) fn marks(
        &self,
        last: Option<Mat4>,
        next: Option<Mat4>,
        material: Option<MaterialId>,
    ) -> impl Iterator<Item = Departure> {
        let (old, new) = self.meshes.split_at(self.finished);
        let new = if self.pending { new } else { old };
        let next = next.filter(|pose| Some(*pose) != last || old != new);
        [(last, old), (next, new)]
            .into_iter()
            .flat_map(move |(pose, meshes)| {
                pose.into_iter().flat_map(move |pose| {
                    meshes
                        .iter()
                        .filter(move |m| material.is_none_or(|id| m.material == id))
                        .map(move |m| Departure {
                            bounds: m.bounds,
                            group: m.group,
                            pose,
                            plain_alpha: m.plain_alpha,
                        })
                })
            })
    }
}

impl Instance {
    /// Only continuous motion uses the old mesh indices. A model or
    /// material replacement leaves discrete marks instead.
    pub fn previous_alpha(&self) -> impl Iterator<Item = (usize, [Vec3; 2])> {
        self.coverage.meshes[..self.coverage.finished]
            .iter()
            .filter(|m| m.plain_alpha)
            .map(|m| (m.mesh, m.bounds))
    }

    /// Meshes newly eligible for accumulation after a material edit.
    /// The old snapshot omits non-integrated layers. Ordinary edits
    /// already mark both placements and need no extra arrival.
    pub(super) fn alpha_arrivals(&self) -> impl Iterator<Item = Departure> {
        let history = &self.coverage;
        let (previous, current) = history.meshes.split_at(history.finished);
        current
            .iter()
            .filter(|m| {
                m.plain_alpha && previous.binary_search_by_key(&m.mesh, |p| p.mesh).is_err()
            })
            .map(|m| Departure {
                bounds: m.bounds,
                group: m.group,
                pose: self.state.pose,
                plain_alpha: true,
            })
    }

    pub(super) fn prepare_coverage(
        &mut self,
        model: &super::models::Model,
        materials: &super::materials::Materials,
    ) {
        if !self.coverage.dirty && !self.coverage.pending {
            return;
        }
        let mut history = std::mem::take(&mut self.coverage);
        history.prepare(model.meshes.iter().enumerate().filter_map(|(index, mesh)| {
            if !self.state.visible || mesh.count == 0 {
                return None;
            }
            let material = materials
                .get(mesh.material)
                .expect("a mesh's material lives");
            let plain_alpha = material.values.plain_alpha();
            if self.draws_blended(&material.values) && !plain_alpha {
                return None;
            }
            Some(Coverage {
                mesh: index,
                material: mesh.material,
                bounds: super::static_edits::grown(
                    self.mesh_bounds(model, index)?,
                    material.displacement_bound(),
                ),
                group: material.values.visibility_group,
                plain_alpha,
            })
        }));
        self.coverage = history;
    }
}

/// Bounds of a vacated mesh or an area whose shading has been replaced.
#[derive(Clone, Copy)]
pub(crate) struct Departure {
    pub bounds: [Vec3; 2],
    pub pose: Mat4,
    pub group: u32,
    /// Only native TAA integrates this layer. FSR reads its alpha masks.
    pub plain_alpha: bool,
}

/// The submitted prefix retires only when the frame finishes. Keep the
/// TAA-only budget separate: an overflow there must not reset FSR.
#[derive(Default)]
pub(crate) struct Departures {
    pub marks: Vec<Departure>,
    submitted: usize,
    /// The two windows can overlap when an edit follows frame submission.
    overflow: bool,
    submitted_overflow: bool,
}

impl Departures {
    fn push(&mut self, mark: Departure) {
        if self.marks.len() >= MAX_FOOTPRINT_DRAWS {
            self.overflow = true;
        } else if !self.overflow {
            self.marks.push(mark);
        }
    }

    fn overflowed(&self) -> bool {
        self.overflow || self.submitted_overflow
    }
}

/// Where changed instances stand and the bounds of vacated meshes.
#[derive(Default)]
pub(crate) struct Footprints {
    pub stands: Vec<(Stand, bool)>,
    pub departures: Departures,
    pub alpha: Departures,
    /// The pending footprints' draws and triangles.
    draws: usize,
    triangles: u64,
}

impl Footprints {
    /// Whether no footprint is pending: a frame then draws none.
    pub fn is_empty(&self) -> bool {
        self.stands.is_empty()
            && self.departures.marks.is_empty()
            && self.alpha.marks.is_empty()
            && !self.overflowed(true)
    }

    pub fn overflowed(&self, taa: bool) -> bool {
        self.departures.overflowed() || (taa && self.alpha.overflowed())
    }

    /// Whether `draws` more footprint draws of `triangles` more triangles fit.
    fn fit(&self, draws: usize, triangles: u64) -> bool {
        self.draws + draws <= MAX_FOOTPRINT_DRAWS
            && self.triangles + triangles <= MAX_FOOTPRINT_TRIANGLES
    }

    fn mark(&mut self, instance: &Instance, material: Option<MaterialId>) {
        if !instance.state.visible || self.departures.overflow {
            return;
        }
        for mark in instance.departures(material) {
            self.mark_bounds(mark);
            if self.departures.overflow {
                return;
            }
        }
    }

    pub(super) fn mark_bounds(&mut self, mark: Departure) {
        if mark.plain_alpha {
            self.alpha.push(mark);
        } else {
            self.departures.push(mark);
        }
    }

    /// Removes any pending stand for `id`, releasing its draw and triangle
    /// budget immediately (e.g. when the instance is removed, hidden, faded,
    /// or escalates to the view-wide signal).
    pub fn remove(&mut self, id: InstanceId) {
        if let Some(pos) = self.stands.iter().position(|(s, _)| s.id == id) {
            let (removed, _) = self.stands.swap_remove(pos);
            self.draws -= removed.draws;
            self.triangles -= removed.triangles;
        }
    }

    /// Begins a frame: each pending footprint is the frame's.
    pub fn begin_frame(&mut self) {
        for queue in [&mut self.departures, &mut self.alpha] {
            queue.submitted = queue.marks.len();
            queue.submitted_overflow |= std::mem::take(&mut queue.overflow);
        }
        for (_, rendered) in &mut self.stands {
            *rendered = true;
        }
    }

    /// Finishes the frame last begun: the footprints it rendered retire.
    pub fn finish_frame(&mut self) {
        for queue in [&mut self.departures, &mut self.alpha] {
            queue.marks.drain(..std::mem::take(&mut queue.submitted));
            queue.submitted_overflow = false;
        }
        if self.stands.is_empty() {
            return;
        }
        self.stands.retain(|(_, rendered)| !rendered);
        self.draws = self.stands.iter().map(|(s, _)| s.draws).sum::<usize>();
        self.triangles = self.stands.iter().map(|(s, _)| s.triangles).sum::<u64>();
    }
}

/// What a mesh drawn with a material needs, where it is drawn, after a change
/// no motion vector describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    /// Its footprint: an opaque or masked mesh that stands where its
    /// triangles lie.
    Footprint,
    /// Nothing: a blended or transmissive mesh, whose coverage every frame
    /// that drew it marked (M-11), or one whose material is marked every
    /// frame it is drawn (its normal layers move or its shader reads the
    /// time: M-16).
    Nothing,
    /// The view-wide signal: its material's shader displaces its vertices
    /// where a footprint drawn without the shader would not mark them.
    ViewWide,
}

impl Scene {
    /// What a mesh drawn with `material` needs (`Need`), on an instance its
    /// material override fades or not (`Instance::fades`): one drawn blended
    /// (`Instance::draws_blended`) marks its own coverage.
    pub(crate) fn need(&self, material: &Material, faded: bool) -> Need {
        let reads_time = material.values.shader.is_some_and(|shader| {
            self.shaders
                .get(shader.shader)
                .is_ok_and(|shader| shader.reads_time)
        });
        let blended = material.values.blended()
            || (faded && material.values.alpha == crate::AlphaMode::Opaque);
        if blended || reads_time || material.record_moves() {
            Need::Nothing
        } else if material.displacement_bound() > 0. {
            Need::ViewWide
        } else {
            Need::Footprint
        }
    }

    /// Hiding/removing an instance has no motion vector. Mark the whole
    /// projected mesh bound, including samples missed by its last jitter.
    pub(crate) fn footprint_departure(&mut self, id: InstanceId) {
        let Some(instance) = self.instances.slots.get(id) else {
            return;
        };
        self.footprints.mark(instance, None);
    }

    /// An edit to emitted or reflected colour can leave the same depth,
    /// motion and coverage. Invalidate only meshes using this material,
    /// including those the jittered samples miss on the edit frame.
    pub(super) fn footprint_colour(&mut self, material: MaterialId, models: &[ModelId]) {
        for &model in models {
            for &id in self.instances.of_model(model) {
                let instance = self.instances.get(id).expect("a listed instance");
                self.footprints.mark(instance, Some(material));
                if self.footprints.departures.overflow {
                    return;
                }
            }
        }
    }

    /// Marks where instance `id` stands (M-23), after an edit no motion
    /// vector describes: at most one pending entry per live instance,
    /// refreshed in place on follow-up edits so displacing-shader and cap
    /// escalations are never bypassed and unfinished frames never duplicate
    /// draws. Where it cannot be marked, past the cap or under a displacing
    /// shader, removes any prior stand for `id` and raises the view-wide
    /// signal (M-9).
    pub(crate) fn footprint_stands(&mut self, id: InstanceId) {
        let Some(instance) = self.instances.slots.get_mut(id) else {
            self.footprints.remove(id);
            return;
        };
        if !instance.state.visible {
            self.footprints.remove(id);
            return;
        }
        let model = self
            .models
            .get(instance.state.model)
            .expect("a visible model");
        instance.coverage.changed(model.meshes.len());
        let faded = instance.fades();
        self.instances.activate(id);
        let (mut draws, mut triangles) = (0, 0);
        let mut view_wide = false;
        for mesh in &model.meshes {
            match self.need(self.drawn_material(mesh.material), faded) {
                Need::Footprint if mesh.count > 0 => {
                    draws += 1;
                    triangles += u64::from(mesh.count / 3);
                }
                Need::Footprint | Need::Nothing => {}
                Need::ViewWide => view_wide = true,
            }
        }
        // Release any prior stand budget for `id` before checking caps or
        // updating its entry, so follow-up edits in the same window or after
        // an unfinished frame never double-count or bypass escalation.
        self.footprints.remove(id);
        let footprints = &mut self.footprints;
        if view_wide || !footprints.fit(draws, triangles) {
            self.instances.raise_view_wide();
        } else if draws > 0 {
            footprints.draws += draws;
            footprints.triangles += triangles;
            footprints.stands.push((
                Stand {
                    id,
                    draws,
                    triangles,
                },
                false,
            ));
        }
    }

    /// Entering or leaving continuous alpha accumulation changes only
    /// TAA's coverage tracking. Leave opaque siblings' history alone.
    pub(super) fn refresh_alpha(&mut self, model: ModelId) {
        for id in self.instances.showing(model) {
            let instance = self
                .instances
                .slots
                .get_mut(id)
                .expect("a visible instance");
            // The mesh list is unchanged and has space for two full
            // snapshots. The edit already queued the old layer's bounds.
            instance.coverage.dirty = true;
            self.instances.activate(id);
        }
    }

    /// Marks where every visible instance showing `model` stands after an edit
    /// of its geometry or of what a material draws on it.
    pub(crate) fn footprint_model_stands(&mut self, model: ModelId) {
        let showing = self.instances.showing(model);
        for id in showing {
            self.footprint_stands(id);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Footprints {
    /// How many stands are pending.
    pub fn pending(&self) -> usize {
        self.stands.len()
    }
}
