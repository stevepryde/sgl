//! What the local-light shadow atlas draws in a frame: which lights cast,
//! where their faces are, which faces changed, and each light's shadow
//! record.
//!
//! The lights that cast a shadow and reach the camera's view are ranked by
//! screen coverage and placed in that order (`atlas`): Godot places lights in
//! cull order, and ranking them gives the room to the lights that matter
//! most. A face is drawn only when what it shows changed (`cache`): its
//! static layer when the face is new to its slot, the visibility mask or a
//! material's caster values changed, a static edit reached it, or what a
//! static caster's shader reads changed where its shader may move or cut it
//! (the frame's time, for a shader that reads it, and its parameters); its
//! moving casters over a copy of that layer when they entered, left, moved
//! or, shaded so, changed what their shaders read or their shader data. A
//! light that moved since the last finished frame has no reusable layer and
//! draws every caster at once.
use super::LocalShadowStats;
use super::atlas::{self, Atlas, Placement};
use super::cache::{Cache, FaceKey, MovingCaster, Shading, Slot};
use super::shape::{LightView, Shape};
use crate::content::identity::{Identity, LightId};
use crate::content::light::Light;
use crate::scene::static_edits::posed_bounds;
use crate::shading::lights::{LOCAL_SHADOW_CUBE, LOCAL_SHADOW_SPOT, LocalShadowRecord};
use crate::view::clusters::ViewVolume;
use crate::view::culling::clip_intersects;
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::pipelines::LayerConstants;
use crate::view::population::{Casters, LightReach, Population, moving_caster_reaches, within};
use crate::view::{LOCAL_SHADOW_NEAR, ViewData};
use crate::{Mobility, Scene};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::ops::Range;

/// A moving caster with its bounds in its model's space and in the world.
type Moving = (MovingCaster, [Vec3; 2], [Vec3; 2]);

/// A static caster whose shaders may change what it casts: its world
/// bounds and what its shaders read (`shaded_statics`).
type Shaded = ([Vec3; 2], Shading);

/// What a frame or capture shows its local-light shadows with: its
/// visibility mask and its time (`FrameInput::elapsed_seconds`), which
/// shaders may read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShadowFrame {
    pub mask: u32,
    pub time: f64,
    pub layers: LayerConstants,
}

/// What a face draws this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    /// Every caster, into the frame atlas: its light moved.
    Full,
    /// The static layer, then a copy of it and the moving casters.
    Layer,
    /// A copy of its static layer and the moving casters.
    Moving,
}

/// One face drawn this frame.
pub(super) struct Face {
    pub work: Work,
    /// Its slot's top-left texel and size.
    pub origin: [u32; 2],
    pub size: u32,
    pub view: ViewData,
    /// Its static casters, or every caster for `Work::Full`.
    pub casters: DrawList,
    /// Its moving casters.
    pub moving: DrawList,
}

pub(super) struct Plan {
    allocation: Atlas,
    cache: Cache,
    /// Frames prepared.
    frame: u64,
    faces: Vec<Face>,
    /// How many of `faces` this frame draws.
    drawn: usize,
    /// Each light's shadow record, at its index.
    records: Vec<LocalShadowRecord>,
    /// The static cluster groups the light being planned reaches.
    reach: LightReach,
    /// Marking static edits: each held light's position and range, and
    /// where in `near_edits` the indices of the edits within it are.
    edit_lights: HashMap<LightId, ((Vec3, f32), Range<usize>)>,
    near_edits: Vec<usize>,
    pub stats: LocalShadowStats,
    /// The last frame's shadowed lights, in the order it ranked and placed
    /// them: largest screen coverage first.
    ranking: Vec<LightId>,
    /// The places `place_lights` gave them, for `prepare`.
    placements: Vec<(LightId, LightView, Placement)>,
    /// What planning gathers, kept between frames so that a frame
    /// allocates nothing once it has grown (AR-14).
    scratch: Scratch,
}

/// The lists planning a frame gathers.
#[derive(Default)]
struct Scratch {
    /// The scene's shaded static casters (`shaded_statics`).
    shaded: Vec<Shaded>,
    /// The scene's moving casters with their bounds.
    moving: Vec<Moving>,
    /// The lights to place, largest coverage first (`candidates`).
    candidates: Vec<(LightId, LightView, f32)>,
    /// One light's: the moving and the shaded static casters its range
    /// reaches, by their index in those lists.
    nearby: Vec<usize>,
    near_shaded: Vec<usize>,
    /// One face's moving casters.
    face_moving: Vec<MovingCaster>,
}

impl Plan {
    /// Nothing placed or drawn yet in an atlas of `size` texels a side.
    pub fn new(size: u32) -> Self {
        Self {
            allocation: Atlas::new(size),
            cache: Cache::default(),
            frame: 0,
            faces: Vec::new(),
            drawn: 0,
            records: Vec::new(),
            reach: LightReach::default(),
            edit_lights: HashMap::new(),
            near_edits: Vec::new(),
            stats: LocalShadowStats::default(),
            ranking: Vec::new(),
            placements: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    /// The last frame's shadowed lights, in the order it ranked and placed
    /// them: largest screen coverage first.
    pub fn ranking(&self) -> &[LightId] {
        &self.ranking
    }

    /// The faces this frame draws.
    pub fn faces(&self) -> &[Face] {
        &self.faces[..self.drawn]
    }

    /// Each light's shadow record, at its index.
    pub fn records(&self) -> &[LocalShadowRecord] {
        &self.records
    }

    /// Places the shadows of `scene`'s casting lights that reach the view
    /// of a camera with `view` and `projection`, when `enabled`, in ranking
    /// order, for the frame `prepare` then plans: each light's place, and
    /// the ranking (`ranking`), which the ray-traced shadow stage's slots
    /// follow.
    pub fn place_lights(&mut self, scene: &Scene, (view, projection): (Mat4, Mat4), enabled: bool) {
        self.begin(scene);
        self.stats = LocalShadowStats::default();
        self.ranking.clear();
        self.placements.clear();
        let volume = ViewVolume::new(projection * view);
        let mut candidates = std::mem::take(&mut self.scratch.candidates);
        gather_candidates(
            scene,
            enabled,
            |light, shadow| {
                volume
                    .reaches(light)
                    .then(|| shadow.coverage(view, projection))
            },
            &mut candidates,
        );
        for &(id, shadow, coverage) in &candidates {
            let Some(placement) = self
                .allocation
                .update(id, coverage, shadow.slots(), self.frame)
            else {
                self.stats.unshadowed += 1;
                continue;
            };
            self.stats.shadowed += 1;
            self.ranking.push(id);
            self.placements.push((id, shadow, placement));
        }
        self.scratch.candidates = candidates;
    }

    /// Plans `frame` of `scene` for the lights `place_lights` placed: where
    /// `draw`, the faces whose content changed and each light's shadow
    /// record; else, where nothing in the frame reads the atlas, no face and
    /// no record, every light without a shadow, and each light's view as
    /// the frame saw it, as a light is seen in a frame that draws it, so a
    /// light that moves while the atlas goes unread still draws everything
    /// at once when it is read again (S-31). The faces it would have drawn
    /// keep what the atlas held (S-36).
    pub fn prepare(
        &mut self,
        drawn: &mut DrawInstances,
        scene: &Scene,
        frame: ShadowFrame,
        draw: bool,
    ) {
        let placements = std::mem::take(&mut self.placements);
        if !draw {
            for &(id, shadow, _) in &placements {
                self.cache.shadowed(id, shadow);
            }
            self.placements = placements;
            return;
        }
        let mut shaded = std::mem::take(&mut self.scratch.shaded);
        shaded_statics(scene, frame.time, &mut shaded);
        let shades = scene.materials.shader_casts();
        // The moving casters and their world bounds.
        let mut moving = std::mem::take(&mut self.scratch.moving);
        moving.clear();
        moving.extend(
            scene
                .instances
                .moving
                .iter()
                .map(|&id| {
                    (
                        id,
                        scene
                            .instances
                            .slots
                            .get(id)
                            .expect("a live moving instance"),
                    )
                })
                .filter(|(_, instance)| instance.state.capture_visible)
                .map(|(id, instance)| {
                    let model = scene.drawn_model(instance.state.model);
                    let caster = MovingCaster {
                        instance: id,
                        pose: instance.state.pose,
                        model: instance.state.model,
                        geometry: model.geometry,
                        deformation: instance
                            .deformation
                            .as_ref()
                            .map_or(0, |deformation| deformation.revision),
                        shaded: shades
                            .then(|| scene.caster_shading(model))
                            .flatten()
                            .map(|caster| (Shading::of(caster, frame.time), instance.shader_data)),
                        material_override: instance.cast_override(model),
                    };
                    // As its shaders may move it, so a caster they move into
                    // a face is among the face's.
                    let bounds = scene.caster_bounds(instance, model);
                    (caster, bounds, posed_bounds(bounds, instance.state.pose))
                }),
        );
        for &(id, shadow, placement) in &placements {
            let layered = self.place(
                drawn,
                scene,
                (Some(&moving), &shaded),
                (id, shadow, placement),
                frame,
            );
            self.records[id.index()] = record(shadow, placement, layered);
        }
        self.placements = placements;
        self.scratch.shaded = shaded;
        self.scratch.moving = moving;
    }

    /// Plans a probe capture at `center` of `scene` for `frame`: the static
    /// layers of every casting light that is
    /// on, when `enabled`, placed by its coverage of the capture's faces,
    /// which the capture samples. A capture shows no moving instances, so it
    /// draws no frame faces, and it changes no frame's statistics.
    pub fn prepare_capture(
        &mut self,
        drawn: &mut DrawInstances,
        scene: &Scene,
        center: Vec3,
        frame: ShadowFrame,
        enabled: bool,
    ) {
        self.begin(scene);
        let mut shaded = std::mem::take(&mut self.scratch.shaded);
        shaded_statics(scene, frame.time, &mut shaded);
        let stats = self.stats;
        let mut candidates = std::mem::take(&mut self.scratch.candidates);
        gather_candidates(
            scene,
            enabled,
            |_, shadow| Some(shadow.capture_coverage(center)),
            &mut candidates,
        );
        for &(id, shadow, coverage) in &candidates {
            if let Some(placement) =
                self.allocation
                    .update(id, coverage, shadow.slots(), self.frame)
            {
                self.place(
                    drawn,
                    scene,
                    (None, &shaded),
                    (id, shadow, placement),
                    frame,
                );
                self.records[id.index()] = record(shadow, placement, true);
            }
        }
        self.stats = stats;
        self.scratch.shaded = shaded;
        self.scratch.candidates = candidates;
    }

    /// Starts planning a frame or capture of `scene`: no faces drawn yet,
    /// every light without a shadow, and the slots its pending static edits
    /// reach stale.
    fn begin(&mut self, scene: &Scene) {
        self.frame += 1;
        self.drawn = 0;
        let edits = &scene.static_edits;
        self.cache.begin(
            scene.id,
            atlas::cell_count(),
            edits.finished(),
            scene.origin(),
        );
        self.allocation.retain(|id| {
            scene
                .lights
                .get(id)
                .is_ok_and(|light| LightView::new(light).is_some())
        });
        self.mark_static_edits(scene);
        self.records.clear();
        self.records
            .resize(scene.lights.capacity(), LocalShadowRecord::NONE);
    }

    /// Marks the slots that the scene's pending static edits reach as stale:
    /// each edit's own bounds, tested first against the range of the light
    /// a slot shows and then against the slot's face, as Godot b130438
    /// pairs instances with the lights whose bounds they meet and dirties
    /// only the paired lights' shadows when one changes
    /// (servers/rendering/renderer_scene_cull.cpp, `_instance_pair` and
    /// `_update_instance`). A face no edit reaches keeps its layer however
    /// many edits there are elsewhere.
    fn mark_static_edits(&mut self, scene: &Scene) {
        let edits = scene.static_edits.pending();
        if edits.is_empty() {
            return;
        }
        // Each light's position and range, as its held slots show it, and
        // the edits within that range.
        let mut lights = std::mem::take(&mut self.edit_lights);
        let mut near = std::mem::take(&mut self.near_edits);
        lights.clear();
        near.clear();
        for (_, slot) in self.cache.held() {
            let key = slot
                .layer
                .or_else(|| slot.face.as_ref().map(|(key, _)| *key))
                .expect("held slots hold content");
            let reach = (key.view.position, key.view.range);
            let found = match lights.get(&key.light) {
                Some((at, found)) if *at == reach => found.clone(),
                _ => {
                    let start = near.len();
                    near.extend((0..edits.len()).filter(|&edit| within(edits[edit], reach)));
                    lights.insert(key.light, (reach, start..near.len()));
                    start..near.len()
                }
            };
            if found.is_empty() {
                continue;
            }
            let view = key.view.face(key.face).view_projection();
            if near[found]
                .iter()
                .any(|&edit| clip_intersects(edits[edit], view))
            {
                *slot = Slot::default();
            }
        }
        self.edit_lights = lights;
        self.near_edits = near;
    }

    /// Plans the faces of light `id`, seen as `shadow` and placed at
    /// `placement`, whose content changed, among the scene's `moving`
    /// casters with their models and world bounds, and its `shaded` static
    /// casters with their world bounds (`shaded_statics`); for a probe
    /// capture, which has no moving casters, only the faces' static layers.
    /// Returns whether its static layers hold its static casters once they
    /// are drawn: whether it stayed still.
    fn place(
        &mut self,
        drawn: &mut DrawInstances,
        scene: &Scene,
        (moving, shaded): (Option<&[Moving]>, &[Shaded]),
        (id, shadow, placement): (LightId, LightView, Placement),
        frame: ShadowFrame,
    ) -> bool {
        let mask = frame.mask;
        let capture = moving.is_none();
        // A light seen differently in the last finished frame moved.
        let moved = !capture
            && self
                .cache
                .light(id)
                .is_some_and(|previous| *previous != shadow);
        if !capture {
            self.cache.shadowed(id, shadow);
        }
        let light = (shadow.position, shadow.range);
        let moving = moving.unwrap_or_default();
        // The moving casters its range reaches.
        let mut nearby = std::mem::take(&mut self.scratch.nearby);
        nearby.clear();
        nearby.extend((0..moving.len()).filter(|&at| within(moving[at].2, light)));
        // The shaded static casters its range reaches.
        let mut near_shaded = std::mem::take(&mut self.scratch.near_shaded);
        near_shaded.clear();
        near_shaded.extend((0..shaded.len()).filter(|&at| within(shaded[at].0, light)));
        let mut face_moving = std::mem::take(&mut self.scratch.face_moving);
        // The static cluster groups its range reaches, found once for every
        // face that draws its static casters.
        let mut reach = std::mem::take(&mut self.reach);
        let mut reached = false;
        for face in (0..shadow.slots()).filter(|&face| shadow.draws(face)) {
            let slot = placement.cell(face);
            let mut view = None;
            // What the shaded static casters that reach the face's view read.
            let shading = near_shaded
                .iter()
                .map(|&at| &shaded[at])
                .filter(|(bounds, _)| {
                    let view = view.get_or_insert_with(|| shadow.face(face));
                    clip_intersects(*bounds, view.view_projection())
                })
                .fold(Shading::default(), |all, (_, shading)| all.and(*shading));
            let key = FaceKey {
                light: id,
                view: shadow,
                face,
                mask,
                casters: scene.materials.casters,
                shading,
                maps: if scene.materials.shader_casts() {
                    frame.layers.material_maps()
                } else {
                    LayerConstants::ALL
                },
            };
            // The face's moving casters: those whose bounds reach its view.
            face_moving.clear();
            face_moving.extend(
                nearby
                    .iter()
                    .map(|&at| &moving[at])
                    .filter(|(caster, bounds, _)| {
                        let view = view.get_or_insert_with(|| shadow.face(face));
                        moving_caster_reaches(*bounds, caster.pose, view.view_projection(), light)
                    })
                    .map(|(caster, _, _)| *caster),
            );
            let held = self.cache.slot(slot);
            let work = if moved {
                Work::Full
            } else if held.layer != Some(key) {
                Work::Layer
            } else if !capture
                && held
                    .face
                    .as_ref()
                    .is_none_or(|(face, drawn)| *face != key || *drawn != face_moving)
            {
                Work::Moving
            } else {
                continue;
            };
            // A capture draws only the static layer, which leaves the frame
            // face as it was where it showed the same static casters.
            let content = if capture {
                held.face.clone().filter(|(face, _)| *face == key)
            } else {
                let mut casters = self.cache.casters();
                casters.extend_from_slice(&face_moving);
                Some((key, casters))
            };
            self.cache.draw(
                slot,
                Slot {
                    layer: (work != Work::Full).then_some(key),
                    face: content,
                },
            );
            let view = view.unwrap_or_else(|| shadow.face(face));
            if work != Work::Moving && !reached {
                reach.find(scene, light);
                reached = true;
            }
            let face = self.face(work, placement.origin(face), placement.size, view);
            let population = |casters| Population::LocalShadow {
                position: light.0,
                range: light.1,
                casters,
                reach: &reach,
            };
            let mask = Some(mask);
            match work {
                Work::Full => {
                    face.casters
                        .build(drawn, scene, &view, mask, population(Casters::All))
                }
                Work::Layer => {
                    face.casters
                        .build(drawn, scene, &view, mask, population(Casters::Static))
                }
                Work::Moving => {}
            }
            if work != Work::Full && !capture {
                face.moving
                    .build(drawn, scene, &view, mask, population(Casters::Moving));
            }
            self.stats.layers_drawn += usize::from(work == Work::Layer);
            self.stats.faces_drawn += 1;
        }
        self.reach = reach;
        self.scratch.nearby = nearby;
        self.scratch.near_shaded = near_shaded;
        self.scratch.face_moving = face_moving;
        !moved
    }

    /// The next face this frame draws, reusing an earlier frame's lists.
    fn face(&mut self, work: Work, origin: [u32; 2], size: u32, view: ViewData) -> &mut Face {
        if self.faces.len() == self.drawn {
            self.faces.push(Face {
                work,
                origin,
                size,
                view,
                casters: DrawList::default(),
                moving: DrawList::default(),
            });
        }
        let face = &mut self.faces[self.drawn];
        self.drawn += 1;
        face.work = work;
        face.origin = origin;
        face.size = size;
        face.view = view;
        face
    }

    /// Commits the last prepared frame, once submitted.
    pub fn finish(&mut self) {
        self.cache.finish();
    }
}

/// The world bounds, grown by their shaders' displacement, of `scene`'s
/// static casters whose materials' shaders may change what they cast
/// (`Scene::caster_shading`), with what those shaders read at `time`: the
/// faces they reach redraw their static layers when that changes. None
/// without such a material. Into `shaded`, emptied first.
fn shaded_statics(scene: &Scene, time: f64, shaded: &mut Vec<Shaded>) {
    shaded.clear();
    if !scene.materials.shader_casts() {
        return;
    }
    shaded.extend(
        scene
            .instances
            .slots
            .iter()
            .filter(|(_, instance)| {
                instance.mobility == Mobility::Static && instance.state.capture_visible
            })
            .filter_map(|(_, instance)| {
                let model = scene.drawn_model(instance.state.model);
                scene.caster_shading(model).map(|caster| {
                    (
                        posed_bounds(scene.shaded_bounds(model), instance.state.pose),
                        Shading::of(caster, time),
                    )
                })
            }),
    );
}

/// The casting lights of `scene` that are on, when `enabled`, with what
/// `coverage` gives them: their screen coverage, or none for a light it
/// leaves out; largest first, then in index order. Into `candidates`,
/// emptied first.
fn gather_candidates(
    scene: &Scene,
    enabled: bool,
    coverage: impl Fn(&Light, &LightView) -> Option<f32>,
    candidates: &mut Vec<(LightId, LightView, f32)>,
) {
    candidates.clear();
    candidates.extend(
        scene
            .lights
            .on()
            .filter(|(_, light)| enabled && light.casts_shadow && light.range > LOCAL_SHADOW_NEAR)
            .filter_map(|(id, light)| {
                let shadow = LightView::new(light)?;
                coverage(light, &shadow).map(|coverage| (id, shadow, coverage))
            }),
    );
    // Each light once: its index settles equal coverages.
    candidates.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then(a.0.index().cmp(&b.0.index())));
}

/// The shadow record of a light seen as `shadow` at `placement`, whose
/// static layers hold its static casters when `layered`.
fn record(shadow: LightView, placement: Placement, layered: bool) -> LocalShadowRecord {
    let texel = 1. / placement.atlas as f32;
    // A face's width at a metre along its axis, over its texels: Bevy's
    // point and spot texel sizes (crates/bevy_pbr/src/render/light.rs).
    let (kind, width, faces) = match shadow.shape {
        Shape::Cube { faces } => (LOCAL_SHADOW_CUBE, 2., u32::from(faces)),
        Shape::Spot { outer_angle, .. } => (LOCAL_SHADOW_SPOT, 2. * outer_angle.tan(), 1),
    };
    let mut record = LocalShadowRecord {
        clip_from_world: Mat4::IDENTITY.to_cols_array_2d(),
        corners: [[0.; 4]; 3],
        size: placement.size as f32 * texel,
        near: LOCAL_SHADOW_NEAR,
        texel_scale: width / placement.size as f32,
        kind,
        layers: u32::from(layered),
        faces,
        padding: [0; 2],
    };
    if let Shape::Spot { .. } = shadow.shape {
        record.clip_from_world = shadow.face(0).view_projection().to_cols_array_2d();
    }
    for face in 0..shadow.slots() {
        let [x, y] = placement.origin(face);
        record.corners[face / 2][face % 2 * 2..][..2]
            .copy_from_slice(&[x as f32 * texel, y as f32 * texel]);
    }
    record
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod dimension_tests {
    use super::*;

    // An existing allocation must be released when its cone closes, before
    // the atlas's normal grace period; stats alone do not expose ownership.
    #[test]
    fn unrepresentable_spot_faces_release_existing_atlas_slots() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let spot = |outer_angle| crate::Light {
            position: Vec3::Z,
            shape: crate::LightShape::Spot {
                direction: Vec3::NEG_Z,
                inner_angle: 0.,
                outer_angle,
                radius: crate::LightShape::DEFAULT_RADIUS,
            },
            casts_shadow: true,
            ..Default::default()
        };
        let light = scene.add_light(&device, &queue, spot(0.4)).unwrap();
        let mut plan = Plan::new(2048);
        for angle in [0., f32::from_bits(1), 1e-40] {
            scene.set_light(&queue, light, spot(0.4)).unwrap();
            plan.allocation.update(light, 1., 1, plan.frame).unwrap();
            assert!(plan.allocation.holds(light));
            scene.set_light(&queue, light, spot(angle)).unwrap();
            plan.begin(&scene);
            assert!(
                !plan.allocation.holds(light),
                "angle {angle} kept its atlas slot"
            );
            assert!(gathered(&scene).is_empty());
        }
        scene.set_light(&queue, light, spot(0.4)).unwrap();
        let candidates = gathered(&scene);
        assert_eq!(
            candidates.len(),
            1,
            "opening the cone restores shadow placement"
        );
        assert!(candidates[0].1.face(0).view_projection().is_finite());
    }

    /// The scene's casting lights, each at coverage 1.
    fn gathered(scene: &Scene) -> Vec<(LightId, LightView, f32)> {
        let mut candidates = Vec::new();
        gather_candidates(scene, true, |_, _| Some(1.), &mut candidates);
        candidates
    }
}
