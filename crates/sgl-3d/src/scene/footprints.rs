//! Instance footprints (the register's M-23): where a live instance changed
//! by an edit no motion vector describes stands, which every view whose frame
//! has the temporal masks marks in its transparency and composition mask until
//! a frame begun after the edit is finished (`view::footprints`,
//! `stages::transparent::footprints`). Departures need no stood-state copy or
//! deferred scene-source freeing: post-#1023 TAA neighborhood/hull clipping +
//! depth disocclusion and FSR3's depth/shading-change disocclusion handle them
//! natively (D-157). A change footprints cannot mark raises the view-wide
//! signal instead (M-9): one past their cap, or one of an instance drawn with
//! a shader that displaces its vertices and is not marked every frame.
use super::Scene;
use super::materials::Material;
use crate::content::identity::{InstanceId, ModelId};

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

/// The scene's pending footprints. Each entry carries whether a frame begun
/// since it was made rendered it, which retires it when that frame is
/// finished, as `Sprites::departed` does.
#[derive(Default)]
pub(crate) struct Footprints {
    /// Where changed live instances stand (at most one entry per live id).
    pub stands: Vec<(Stand, bool)>,
    /// The pending footprints' draws and triangles.
    draws: usize,
    triangles: u64,
}

impl Footprints {
    /// Whether no footprint is pending: a frame then draws none.
    pub fn is_empty(&self) -> bool {
        self.stands.is_empty()
    }

    /// Whether `draws` more footprint draws of `triangles` more triangles fit.
    fn fit(&self, draws: usize, triangles: u64) -> bool {
        self.draws + draws <= MAX_FOOTPRINT_DRAWS
            && self.triangles + triangles <= MAX_FOOTPRINT_TRIANGLES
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
        for (_, rendered) in &mut self.stands {
            *rendered = true;
        }
    }

    /// Finishes the frame last begun: the footprints it rendered retire.
    pub fn finish_frame(&mut self) {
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

    /// Marks where instance `id` stands (M-23), after an edit no motion
    /// vector describes: at most one pending entry per live instance,
    /// refreshed in place on follow-up edits so displacing-shader and cap
    /// escalations are never bypassed and unfinished frames never duplicate
    /// draws. Where it cannot be marked, past the cap or under a displacing
    /// shader, removes any prior stand for `id` and raises the view-wide
    /// signal (M-9).
    pub(crate) fn footprint_stands(&mut self, id: InstanceId) {
        let Some(instance) = self.instances.slots.get(id) else {
            self.footprints.remove(id);
            return;
        };
        if !instance.state.visible {
            self.footprints.remove(id);
            return;
        }
        let model = self.drawn_model(instance.state.model);
        let (mut draws, mut triangles) = (0, 0);
        let mut view_wide = false;
        for mesh in &model.meshes {
            match self.need(self.drawn_material(mesh.material), instance.fades()) {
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
