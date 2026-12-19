//! What each slot of the atlas holds, as of the last finished frame, and
//! what this frame changes. A slot's static layer (in the static atlas) is
//! its face's static casters; its frame face (in the frame atlas) is that
//! layer with the face's moving casters drawn over it. Either is reusable
//! while what it shows is unchanged: its `FaceKey`, the static edits that
//! reach it and, for the frame face, its moving casters. Unreal's cached
//! shadow maps for movable lights and HDRP's mixed cached shadows document
//! the technique (their documentation only).
//!
//! What a frame draws commits at `finish_frame` (S3D-4): a slot drawn in a
//! frame that is abandoned, or submitted but not finished, holds nothing
//! reusable.
//!
//! What a slot holds is kept in the render frame of the scene's origin it
//! was drawn at. A frame whose scene moved its origin since translates the
//! lights and moving casters it records into its own (the architecture's
//! History contract), and its layers stay valid: a layer is depth from its
//! light, which the scene translated alike.
use super::shape::LightView;
use crate::content::identity::{InstanceId, LightId, ModelId};
use crate::scene::CasterShading;
use crate::scene::origin::translated;
use crate::view::pipelines::LayerConstants;
use glam::{DVec3, Mat4};
use std::collections::HashMap;

/// What a face's static layer shows, apart from static edits: when it
/// changes, the layer is stale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FaceKey {
    pub light: LightId,
    pub view: LightView,
    pub face: usize,
    /// The frame's visibility mask.
    pub mask: u32,
    /// The scene's material caster revision (`Materials::casters`).
    pub casters: u64,
    /// What the shaders of the static casters that reach the face, and may
    /// change what they cast, read (`Scene::caster_shading`).
    pub shading: Shading,
    /// Diagnostic map switches used to evaluate custom masked coverage.
    pub maps: LayerConstants,
}

/// What the shaders that may change what casters cast read, as of a frame:
/// the frame's time (`FrameInput::elapsed_seconds`) where one reads it, the
/// resolved primary sun bits where a masked one reads it, and the latest of
/// their parameter revisions (`Material::parameters`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Shading {
    pub time: Option<f64>,
    pub primary_sun: Option<[u32; 6]>,
    pub parameters: u64,
}

impl Shading {
    /// What `caster` reads at `time` and `primary_sun`.
    pub fn of(caster: CasterShading, time: f64, primary_sun: [u32; 6]) -> Self {
        Self {
            time: caster.reads_time.then_some(time),
            primary_sun: caster.reads_sun.then_some(primary_sun),
            parameters: caster.parameters,
        }
    }

    /// What either reads.
    pub fn and(self, other: Self) -> Self {
        Self {
            time: self.time.or(other.time),
            primary_sun: self.primary_sun.or(other.primary_sun),
            parameters: self.parameters.max(other.parameters),
        }
    }
}

/// A moving instance a face draws, as it drew it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MovingCaster {
    pub instance: InstanceId,
    pub pose: Mat4,
    pub model: ModelId,
    /// Its model's geometry (`Model::geometry`).
    pub geometry: u64,
    /// Its deformation's revision (`InstanceDeformation::revision`); zero
    /// when it does not deform.
    pub deformation: u64,
    /// What its shaders read, and its shader data
    /// (`Scene::set_instance_shader_data`), where its materials' shaders may
    /// change what it casts (`Scene::caster_shading`).
    pub shaded: Option<(Shading, [f32; 4])>,
    /// What its casters take of its material override
    /// (`Instance::cast_override`).
    pub material_override: (bool, Option<crate::MaterialOverride>),
}

/// What a slot holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Slot {
    pub scatter: Option<super::super::ScatterKey>,
    /// Its static layer, in the static atlas.
    pub layer: Option<FaceKey>,
    /// Its frame face, in the frame atlas: the static casters of a key and
    /// these moving ones.
    pub face: Option<(FaceKey, Vec<MovingCaster>)>,
}

/// A camera examines static edit bounds every frame. A refresh may skip
/// any number of frames, including one that retired edits it never saw.
#[derive(Clone, Copy)]
pub(super) enum Revision {
    Frames(u64),
    Edits(u64),
}

/// The atlas's slots and shadowed lights as of the last finished frame, and
/// what the frame being rendered changes.
#[derive(Default)]
pub(super) struct Cache {
    slots: Vec<Slot>,
    /// Each shadowed light's view in the last finished frame.
    lights: HashMap<LightId, LightView>,
    /// The last submission's static edit revision.
    examined: Option<Revision>,
    /// The scene the slots show.
    scene: Option<u64>,
    /// The scene's render origin what the slots and lights record is in.
    origin: DVec3,
    pending: Pending,
    /// Lists of a face's moving casters that a face drawn again or an
    /// abandoned frame let go of, emptied, which the next faces drawn take
    /// (`casters`), so a face drawn every frame allocates none (AR-14).
    spare: Vec<Vec<MovingCaster>>,
}

#[derive(Default)]
struct Pending {
    slots: Vec<(usize, Slot)>,
    lights: HashMap<LightId, LightView>,
    examined: Option<Revision>,
}

impl Cache {
    /// Starts a frame of scene `scene` with `slots` slots, whose static
    /// edits are at `revision`, at render origin `origin`:
    /// the previous frame's changes are dropped unless it finished,
    /// everything is stale for another scene or when a finished frame's
    /// edits went unexamined, and what is kept is translated into the
    /// origin's render frame.
    pub fn begin(&mut self, scene: u64, slots: usize, revision: Revision, origin: DVec3) {
        // Emptied in place, so its lists keep their room (AR-14).
        for (_, content) in self.pending.slots.drain(..) {
            if let Some((_, mut casters)) = content.face {
                casters.clear();
                self.spare.push(casters);
            }
        }
        self.pending.lights.clear();
        self.pending.examined = Some(revision);
        let current = self.scene == Some(scene)
            && match (self.examined, revision) {
                (Some(Revision::Frames(previous)), Revision::Frames(now)) => previous + 1 >= now,
                (Some(Revision::Edits(previous)), Revision::Edits(now)) => previous == now,
                _ => false,
            };
        if !current || self.slots.len() != slots {
            for slot in self.slots.drain(..) {
                if let Some((_, mut casters)) = slot.face {
                    casters.clear();
                    self.spare.push(casters);
                }
            }
            self.slots.resize_with(slots, Slot::default);
            self.lights.clear();
        } else if origin != self.origin {
            self.move_origin((origin - self.origin).as_vec3());
        }
        self.scene = Some(scene);
        self.origin = origin;
    }

    /// Translates what the slots and lights record by `by`, as the scene
    /// translated its lights and instances.
    fn move_origin(&mut self, by: glam::Vec3) {
        let moved = |key: &mut FaceKey| key.view.position -= by;
        for slot in &mut self.slots {
            if let Some(eye) = slot.scatter.as_mut().and_then(|s| s.eye.as_mut()) {
                *eye = (glam::Vec3::from_array(eye.map(f32::from_bits)) - by)
                    .to_array()
                    .map(f32::to_bits);
            }
            if let Some(key) = &mut slot.layer {
                moved(key);
            }
            if let Some((key, casters)) = &mut slot.face {
                moved(key);
                for caster in casters {
                    caster.pose = translated(caster.pose, by);
                }
            }
        }
        for view in self.lights.values_mut() {
            view.position -= by;
        }
    }

    pub fn slot(&self, slot: usize) -> &Slot {
        &self.slots[slot]
    }

    /// Every slot with content, for static edits to mark.
    pub fn held(&mut self) -> impl Iterator<Item = (usize, &mut Slot)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter(|(_, slot)| slot.layer.is_some() || slot.face.is_some())
    }

    /// `light`'s view in the last finished frame, while it had a shadow.
    pub fn light(&self, light: LightId) -> Option<&LightView> {
        self.lights.get(&light)
    }

    /// `light` has a shadow this frame, seen as `view`.
    pub fn shadowed(&mut self, light: LightId, view: LightView) {
        self.pending.lights.insert(light, view);
    }

    /// This frame draws `slot` to hold `content`. Until the frame finishes,
    /// the slot holds nothing reusable.
    pub fn draw(&mut self, slot: usize, content: Slot) {
        if let Some((_, mut casters)) = std::mem::take(&mut self.slots[slot]).face {
            casters.clear();
            self.spare.push(casters);
        }
        self.pending.slots.push((slot, content));
    }

    /// An empty list for a face's moving casters: one let go of before,
    /// where there is one.
    pub fn casters(&mut self) -> Vec<MovingCaster> {
        self.spare.pop().unwrap_or_default()
    }

    /// Commits the frame last begun, once submitted.
    pub fn finish(&mut self) {
        for (slot, content) in self.pending.slots.drain(..) {
            self.slots[slot] = content;
        }
        // The frame's lights become the finished ones, and the map they
        // replace, emptied, the next frame's.
        std::mem::swap(&mut self.lights, &mut self.pending.lights);
        self.pending.lights.clear();
        self.examined = self.pending.examined.take().or(self.examined);
    }
}
