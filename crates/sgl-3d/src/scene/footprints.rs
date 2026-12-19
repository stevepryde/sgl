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
    reach: f32,
    material: MaterialId,
    bounds: [Vec3; 2],
    group: u32,
}

/// Reuse one allocation. The finished frame occupies the prefix, a changed
/// frame being rendered the tail. Rigid movement changes only the pose.
#[derive(Default)]
pub(super) struct CoverageHistory {
    meshes: Vec<Coverage>,
    finished: usize,
    pending: bool,
    pub dirty: bool,
}

impl CoverageHistory {
    /// Allocate on the edit. Keep room for both the finished frame and
    /// its replacement, even if an earlier model had more meshes.
    fn changed(&mut self, count: usize) {
        let capacity = self.meshes.len().max(count) + count;
        self.meshes.reserve_exact(capacity - self.meshes.len());
        self.dirty = true;
    }

    fn prepare(&mut self, meshes: impl Iterator<Item = Coverage>) {
        self.meshes.truncate(self.finished);
        self.meshes.extend(meshes);
        self.pending = true;
        self.dirty = false;
    }

    pub(super) fn finish(&mut self) {
        if self.pending {
            self.meshes.drain(..self.finished);
            self.finished = self.meshes.len();
            self.pending = false;
        }
    }

    pub(super) fn old_marks(
        &self,
        pose: Option<Mat4>,
        material: Option<MaterialId>,
    ) -> impl Iterator<Item = Departure> {
        let old = &self.meshes[..self.finished];
        pose.into_iter().flat_map(move |pose| {
            old.iter()
                .filter(move |m| material.is_none_or(|id| m.material == id))
                .map(move |m| Departure {
                    bounds: m.bounds,
                    reach: m.reach,
                    group: m.group,
                    pose,
                    scatter_box: None,
                })
        })
    }

    pub(super) fn new_marks(
        &self,
        pose: Option<Mat4>,
        material: Option<MaterialId>,
    ) -> impl Iterator<Item = Departure> {
        let (old, new) = self.meshes.split_at(self.finished);
        let new = if self.pending { new } else { old };
        pose.into_iter().flat_map(move |pose| {
            new.iter()
                .filter(move |m| material.is_none_or(|id| m.material == id))
                .map(move |m| Departure {
                    bounds: m.bounds,
                    reach: m.reach,
                    group: m.group,
                    pose,
                    scatter_box: None,
                })
        })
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
                            reach: m.reach,
                            group: m.group,
                            pose,
                            scatter_box: None,
                        })
                })
            })
    }
}

impl Instance {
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
            if self.draws_blended(&material.values) {
                return None;
            }
            Some(Coverage {
                reach: material.values.outline.map_or(0., |ink| ink.max_pixels),
                material: mesh.material,
                bounds: super::static_edits::grown(
                    self.mesh_bounds(model, index)?,
                    material.displacement_bound(),
                ),
                group: material.values.visibility_group,
            })
        }));
        self.coverage = history;
    }
}

/// Bounds of a vacated mesh or an area whose shading has been replaced.
#[derive(PartialEq)]
pub(crate) struct Departure {
    pub reach: f32,
    pub bounds: [Vec3; 2],
    pub pose: Mat4,
    pub group: u32,
    /// Exact scatter chunk footprint state when present, preserving both
    /// submitted rounded coverage and live chunk identity across `move_origin`.
    pub scatter_box: Option<super::scatter::ScatterFootprint>,
}

impl Departure {
    fn try_merge(&mut self, mark: &Departure) -> bool {
        if self.group != mark.group {
            return false;
        }
        match (&mut self.scatter_box, &mark.scatter_box) {
            (Some(a), Some(b)) if a.same_chunk(b) => {
                self.bounds = a.merge(b);
                self.reach = self.reach.max(mark.reach);
                true
            }
            (None, None) if self.bounds == mark.bounds && self.pose == mark.pose => {
                self.reach = self.reach.max(mark.reach);
                true
            }
            _ => false,
        }
    }
}

#[derive(Default)]
struct FootprintWindow {
    departures: Vec<Departure>,
    rims: Vec<(InstanceId, Option<MaterialId>)>,
    overflow: bool,
}

impl FootprintWindow {
    fn clear(&mut self) {
        self.departures.clear();
        self.rims.clear();
        self.overflow = false;
    }

    fn is_empty(&self) -> bool {
        self.departures.is_empty() && self.rims.is_empty() && !self.overflow
    }

    fn push_departure(&mut self, mark: Departure) {
        if self.overflow {
            return;
        }
        if self.departures.iter_mut().any(|d| d.try_merge(&mark)) {
            return;
        }
        if self.departures.len() >= MAX_FOOTPRINT_DRAWS {
            self.overflow = true;
        } else {
            self.departures.push(mark);
        }
    }

    fn push_rim(&mut self, id: InstanceId, only: Option<MaterialId>) {
        if self.overflow {
            return;
        }
        let mut merged = only;
        let mut idx = 0;
        while idx < self.rims.len() {
            let (eid, eonly) = self.rims[idx];
            if eid == id && (eonly == merged || eonly.is_none() || merged.is_none()) {
                if eonly.is_none() {
                    merged = None;
                }
                self.rims.remove(idx);
                continue;
            }
            idx += 1;
        }
        if self.rims.len() >= MAX_FOOTPRINT_DRAWS {
            self.overflow = true;
        } else {
            self.rims.push((id, merged));
        }
    }
}

/// The scene's pending footprints. Two independent windows separate the
/// currently pending/in-flight frame (`current`, against `drawn`) from edits
/// made after `begin_frame` (`next`, against `rendered`), so finishing retires
/// `current` cleanly while a discarded retry drops `next` without leaking
/// abandoned poses or reaches.
#[derive(Default)]
pub(crate) struct Footprints {
    /// Where changed live instances stand (at most one entry per live id).
    pub stands: Vec<(Stand, bool)>,
    current: FootprintWindow,
    next: FootprintWindow,
    in_flight: bool,
    live: Vec<Departure>,
    /// Per-attempt overflow from combining `current` departures with live rims;
    /// cleared on each new attempt so a discarded frame cannot poison a retry.
    live_overflow: bool,
    /// The pending footprints' draws and triangles.
    draws: usize,
    triangles: u64,
}

impl Footprints {
    /// Whether no footprint is pending: a frame then draws none.
    pub fn is_empty(&self) -> bool {
        self.stands.is_empty()
            && self.current.is_empty()
            && self.next.is_empty()
            && !self.live_overflow
    }

    pub fn overflowed(&self) -> bool {
        self.current.overflow || self.live_overflow
    }

    /// Whether `draws` more footprint draws of `triangles` more triangles fit.
    fn fit(&self, draws: usize, triangles: u64) -> bool {
        self.draws + draws <= MAX_FOOTPRINT_DRAWS
            && self.triangles + triangles <= MAX_FOOTPRINT_TRIANGLES
    }

    pub(super) fn mark(&mut self, instance: &Instance, material: Option<MaterialId>) {
        if !instance.state.visible {
            return;
        }
        for mark in instance.drawn_departures(material) {
            self.current.push_departure(mark);
        }
        if self.in_flight {
            for mark in instance.rendered_departures(material) {
                self.next.push_departure(mark);
            }
        }
    }

    pub(super) fn mark_bounds(&mut self, mark: Departure) {
        if self.in_flight {
            self.next.push_departure(Departure {
                reach: mark.reach,
                bounds: mark.bounds,
                pose: mark.pose,
                group: mark.group,
                scatter_box: mark.scatter_box,
            });
        }
        self.current.push_departure(mark);
    }

    pub(crate) fn move_origin(&mut self, to: Vec3) {
        let rebase = |mark: &mut Departure| {
            if let Some(sf) = &mut mark.scatter_box {
                mark.bounds = sf.rebase(to);
            } else {
                mark.pose = super::origin::translated(mark.pose, to);
            }
        };
        for mark in &mut self.current.departures {
            rebase(mark);
        }
        for mark in &mut self.next.departures {
            rebase(mark);
        }
        for mark in &mut self.live {
            rebase(mark);
        }
    }

    pub(crate) fn moves_finitely(&self, to: Vec3) -> bool {
        self.current
            .departures
            .iter()
            .chain(self.next.departures.iter())
            .chain(self.live.iter())
            .all(|mark| {
                if let Some(sf) = &mark.scatter_box {
                    sf.fits_origin(to)
                } else {
                    super::origin::translated(mark.pose, to).is_finite()
                }
            })
    }

    #[cfg(test)]
    pub(crate) fn departure_count(&self) -> usize {
        self.current.departures.len() + self.next.departures.len()
    }

    #[cfg(test)]
    pub(crate) fn current_departures(&self) -> &[Departure] {
        &self.current.departures
    }

    /// Removes any pending stand for `id`, releasing its draw and triangle
    /// budget immediately without touching live rim entries.
    fn remove_stand(&mut self, id: InstanceId) {
        if let Some(pos) = self.stands.iter().position(|(s, _)| s.id == id) {
            let (removed, _) = self.stands.swap_remove(pos);
            self.draws -= removed.draws;
            self.triangles -= removed.triangles;
        }
    }

    /// Removes any pending stand and live rim entries for `id` when it is
    /// hidden or removed, releasing budget immediately.
    pub fn remove(&mut self, id: InstanceId) {
        self.remove_stand(id);
        self.current.rims.retain(|&(eid, _)| eid != id);
        self.next.rims.retain(|&(eid, _)| eid != id);
    }

    pub fn bounds(&self) -> impl Iterator<Item = &Departure> {
        self.live.iter()
    }

    fn push_live(&mut self, mark: Departure) {
        if self.live_overflow {
            return;
        }
        if self.live.iter_mut().any(|d| d.try_merge(&mark)) {
            return;
        }
        if self.live.len() >= MAX_FOOTPRINT_DRAWS {
            self.live_overflow = true;
        } else {
            self.live.push(mark);
        }
    }

    /// Begins a frame: each pending footprint is the frame's.
    pub fn begin_frame(&mut self, instances: &super::instances::Instances) {
        if self.in_flight {
            // The previous attempt was discarded without finishing; drop its
            // counterfactual `rendered`-pose window while keeping `current`.
            self.next.clear();
        }
        self.in_flight = true;
        self.live.clear();
        self.live_overflow = false;
        for i in 0..self.current.departures.len() {
            let mark = Departure {
                reach: self.current.departures[i].reach,
                bounds: self.current.departures[i].bounds,
                pose: self.current.departures[i].pose,
                group: self.current.departures[i].group,
                scatter_box: self.current.departures[i].scatter_box,
            };
            self.push_live(mark);
            if self.live_overflow {
                break;
            }
        }
        if !self.live_overflow {
            for i in 0..self.current.rims.len() {
                let (id, only) = self.current.rims[i];
                let Some(instance) = instances.slots.get(id) else {
                    continue;
                };
                if !instance.state.visible {
                    continue;
                }
                for mark in instance
                    .coverage
                    .marks(None, Some(instance.state.pose), only)
                {
                    self.push_live(mark);
                    if self.live_overflow {
                        break;
                    }
                }
                if self.live_overflow {
                    break;
                }
            }
        }
        for (_, rendered) in &mut self.stands {
            *rendered = true;
        }
    }

    /// Finishes the frame last begun: the footprints it rendered retire.
    pub fn finish_frame(&mut self) {
        self.current.clear();
        std::mem::swap(&mut self.current, &mut self.next);
        self.in_flight = false;
        self.live.clear();
        self.live_overflow = false;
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
                if self.footprints.current.overflow
                    && (!self.footprints.in_flight || self.footprints.next.overflow)
                {
                    return;
                }
            }
        }
    }

    /// Retain the submitted rim and the new projected reach separately.
    /// A live triangle footprint by itself misses the expanded back faces.
    fn mark_rims(&mut self, id: InstanceId, only: Option<MaterialId>) {
        let Some(instance) = self.instances.slots.get(id) else {
            return;
        };
        if !instance.state.visible {
            return;
        }
        let model = self.models.get(instance.state.model).expect("live model");
        let has_rim = model.meshes.iter().any(|mesh| {
            let material = &self.drawn_material(mesh.material).values;
            mesh.count > 0
                && only.is_none_or(|id| id == mesh.material)
                && material.outline.is_some()
                && !instance.draws_blended(material)
        });
        let mut had_drawn_rim = false;
        for mark in instance.drawn_departures(only) {
            if mark.reach > 0. {
                had_drawn_rim = true;
                self.footprints.current.push_departure(mark);
            } else if has_rim {
                self.footprints.current.push_departure(mark);
            }
        }
        if had_drawn_rim || has_rim {
            self.footprints.current.push_rim(id, only);
        }
        if self.footprints.in_flight {
            let mut had_rendered_rim = false;
            for mark in instance.rendered_departures(only) {
                if mark.reach > 0. {
                    had_rendered_rim = true;
                    self.footprints.next.push_departure(mark);
                } else if has_rim {
                    self.footprints.next.push_departure(mark);
                }
            }
            if had_rendered_rim || has_rim {
                self.footprints.next.push_rim(id, only);
            }
        }
    }

    pub(super) fn footprint_ink(&mut self, id: MaterialId, models: &[ModelId]) {
        for &model in models {
            let count = self.models.get(model).expect("live model").meshes.len();
            for instance in self.instances.showing(model) {
                self.mark_rims(instance, Some(id));
                self.instances
                    .slots
                    .get_mut(instance)
                    .unwrap()
                    .coverage
                    .changed(count);
                self.instances.activate(instance);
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
        if self.materials.counts.holds_outlines() {
            self.mark_rims(id, None);
        }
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
        self.footprints.remove_stand(id);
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
