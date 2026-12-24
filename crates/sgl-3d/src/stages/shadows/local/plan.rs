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
//! moving instance that draws nothing into a shadow (its meshes blended,
//! faded or out of the frame's visibility mask) is no moving caster: it
//! redraws no face, and one that stops drawing leaves its faces, whose copy
//! of the static layer erases its shadow. A light that moved since the last
//! finished frame has no reusable layer and draws every caster at once.
use super::LocalShadowStats;
use super::atlas::{self, Atlas, Placement};
use super::cache::{Cache, FaceKey, MovingCaster, Revision, Shading, Slot};
use super::shape::{LightView, Shape};
use crate::content::identity::{Identity, LightId};
use crate::content::light::Light;
use crate::scene::static_edits::posed_bounds;
use crate::shading::lights::{LOCAL_SHADOW_CUBE, LOCAL_SHADOW_SPOT, LocalShadowRecord};
use crate::view::clusters::ViewVolume;
use crate::view::culling::clip_intersects;
use crate::view::draw_list::{DrawInstances, DrawList, moving_caster_draws};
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
/// visibility mask, its time (`FrameInput::elapsed_seconds`), its resolved
/// primary directional light, and diagnostic map switches, which shaders may
/// read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShadowFrame {
    pub eye: Vec3,
    pub mask: u32,
    pub time: f64,
    pub primary_sun: crate::shading::uniforms::PrimarySunUniform,
    pub layers: LayerConstants,
}

/// What a face draws this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    /// Every caster, for a moved light or a live probe refresh.
    Full,
    /// The static layer, then a copy of it and the moving casters.
    Layer,
    /// A copy of its static layer and the moving casters.
    Moving,
}

/// One face drawn this frame.
pub(super) struct Face {
    pub scatter: Option<(Vec3, f32)>,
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
    /// Live probes keep just the complete face, without a static layer.
    refresh: bool,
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
    /// The lights admitted to a requested atlas, with their face locations.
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
    /// Eligible lights in descending coverage order.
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
            refresh: false,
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
            placements: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    /// One independent atlas shared by all the renderer's live probes.
    pub fn refresh(size: u32) -> Self {
        Self {
            refresh: true,
            ..Self::new(size)
        }
    }

    /// Eligible camera lights in descending coverage order, before placement.
    pub fn ranking(&self) -> impl Iterator<Item = LightId> + '_ {
        self.scratch.candidates.iter().map(|&(id, _, _)| id)
    }

    /// The faces this frame draws.
    pub fn faces(&self) -> &[Face] {
        &self.faces[..self.drawn]
    }

    /// Each light's shadow record, at its index.
    pub fn records(&self) -> &[LocalShadowRecord] {
        &self.records
    }

    /// Rank once for both the traced mask and any maps the view needs.
    pub fn rank_lights(&mut self, scene: &Scene, (view, projection): (Mat4, Mat4), enabled: bool) {
        self.begin(scene);
        self.stats = LocalShadowStats::default();
        let volume = ViewVolume::new(projection * view);
        gather_candidates(
            scene,
            enabled,
            |id, light, shadow| {
                if volume.reaches(light) {
                    Some(shadow.coverage(view, projection))
                } else {
                    // A reflected hit may see this light outside the camera.
                    self.records[id.index()] = LocalShadowRecord::UNAVAILABLE;
                    None
                }
            },
            &mut self.scratch.candidates,
        );
    }

    /// Place the ranked lights and plan changed faces only for map readers.
    /// On a traced-only frame remember light motion (S-31) but commit no
    /// face, so the next reader compares against actual atlas content (S-36).
    pub fn prepare(
        &mut self,
        drawn: &mut DrawInstances,
        scene: &Scene,
        frame: ShadowFrame,
        draw: bool,
    ) {
        if !draw {
            self.stats.shadowed = self.scratch.candidates.len();
            for &(id, shadow, _) in &self.scratch.candidates {
                self.records[id.index()] = LocalShadowRecord::UNAVAILABLE;
                self.cache.shadowed(id, shadow);
            }
            return;
        }
        self.allocate();
        self.stats.shadowed = self.placements.len();
        self.stats.unshadowed = self.scratch.candidates.len() - self.placements.len();
        if self.placements.is_empty() {
            return;
        }
        let placements = std::mem::take(&mut self.placements);
        let mut shaded = std::mem::take(&mut self.scratch.shaded);
        let sun_bits = frame.primary_sun.bits();
        shaded_statics(scene, frame.mask, frame.time, sun_bits, &mut shaded);
        let shades = scene.materials.shader_casts();
        // The moving casters and their world bounds. With only instances
        // that draw among them, a face whose list is as it was holds what it
        // shows, and one whose list emptied is copied once more.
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
                .map(|(id, instance)| (id, instance, scene.drawn_model(instance.state.model)))
                .filter(|(_, instance, model)| {
                    moving_caster_draws(scene, Some(frame.mask), instance, model)
                })
                .map(|(id, instance, model)| {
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
                            .then(|| scene.caster_shading(instance, model, Some(frame.mask)))
                            .flatten()
                            .map(|caster| {
                                (
                                    Shading::of(caster, frame.time, sun_bits),
                                    instance.shader_data,
                                )
                            }),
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
            self.records[id.index()] = record(shadow, placement, self.refresh || layered);
        }
        self.placements = placements;
        self.scratch.shaded = shaded;
        self.scratch.moving = moving;
    }

    /// Captures rank about the probe, including lights the camera cannot see.
    pub fn rank_capture(&mut self, scene: &Scene, center: Vec3, enabled: bool) {
        self.begin(scene);
        gather_candidates(
            scene,
            enabled,
            |_, _, shadow| Some(shadow.capture_coverage(center)),
            &mut self.scratch.candidates,
        );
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
        self.rank_capture(scene, center, enabled);
        self.allocate();
        if self.placements.is_empty() {
            return;
        }
        let placements = std::mem::take(&mut self.placements);
        let mut shaded = std::mem::take(&mut self.scratch.shaded);
        shaded_statics(
            scene,
            frame.mask,
            frame.time,
            frame.primary_sun.bits(),
            &mut shaded,
        );
        let stats = self.stats;
        for &(id, shadow, placement) in &placements {
            self.place(
                drawn,
                scene,
                (None, &shaded),
                (id, shadow, placement),
                frame,
            );
            self.records[id.index()] = record(shadow, placement, true);
        }
        self.placements = placements;
        self.stats = stats;
        self.scratch.shaded = shaded;
    }

    fn allocate(&mut self) {
        let candidates = &self.scratch.candidates;
        self.allocation.place(
            candidates
                .iter()
                .map(|&(id, shadow, coverage)| (id, coverage, shadow.slots())),
            self.frame,
        );
        self.placements.clear();
        for &(id, shadow, _) in candidates {
            if let Some(placement) = self.allocation.placed(id) {
                self.placements.push((id, shadow, placement));
            } else {
                self.records[id.index()] = LocalShadowRecord::UNAVAILABLE;
            }
        }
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
            if self.refresh {
                Revision::Edits(edits.edits())
            } else {
                Revision::Frames(edits.finished())
            },
            scene.origin(),
        );
        self.allocation.retain(|id| {
            scene
                .lights
                .get(id)
                .is_ok_and(|light| LightView::new(light).is_some())
        });
        if !self.refresh {
            self.mark_static_edits(scene);
        }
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
        if scene.static_edits.has_unbounded() {
            for (_, slot) in self.cache.held() {
                *slot = Slot::default();
            }
            return;
        }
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
            // Scatter belongs to the frame face, never the reusable layer.
            let scatter = if capture || self.refresh {
                None
            } else {
                super::super::scatter_key(scene, frame, false, |bounds| {
                    let clip = view
                        .get_or_insert_with(|| shadow.face(face))
                        .view_projection();
                    crate::view::draw_list::gpu::scatter::local_reaches(bounds, clip, light)
                })
            };
            let held = self.cache.slot(slot);
            let changed = scatter != held.scatter
                || held
                    .face
                    .as_ref()
                    .is_none_or(|(face, drawn)| *face != key || *drawn != face_moving);
            let work = if moved || (self.refresh && changed) {
                Work::Full
            } else if self.refresh {
                continue;
            } else if held.layer != Some(key) {
                Work::Layer
            } else if !capture && changed {
                Work::Moving
            } else {
                continue;
            };
            // A capture draws only the static layer, which leaves the frame
            // face as it was where it showed the same static casters.
            let stored_scatter = if capture { held.scatter } else { scatter };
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
                    scatter: stored_scatter,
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
                face.moving.build_moving(
                    drawn,
                    scene,
                    mask,
                    &population(Casters::Moving),
                    face_moving.iter().map(|caster| caster.instance),
                );
            }
            self.faces[self.drawn - 1].scatter = scatter.map(|_| light);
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
                scatter: None,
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
/// (`Scene::caster_shading`), with what those shaders read at `time` and
/// `primary_sun`: the faces they reach redraw their static layers when that
/// changes. None without such a material. Into `shaded`, emptied first.
fn shaded_statics(
    scene: &Scene,
    mask: u32,
    time: f64,
    primary_sun: [u32; 6],
    shaded: &mut Vec<Shaded>,
) {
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
                scene
                    .caster_shading(instance, model, Some(mask))
                    .map(|caster| {
                        (
                            posed_bounds(scene.shaded_bounds(model), instance.state.pose),
                            Shading::of(caster, time, primary_sun),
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
    mut coverage: impl FnMut(LightId, &Light, &LightView) -> Option<f32>,
    candidates: &mut Vec<(LightId, LightView, f32)>,
) {
    candidates.clear();
    candidates.extend(
        scene
            .lights
            .on()
            .filter(|(_, light)| enabled && crate::view::local_shadow_eligible(light))
            .filter_map(|(id, light)| {
                let shadow = LightView::new(light)?;
                coverage(id, light, &shadow).map(|coverage| (id, shadow, coverage))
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
impl super::Local {
    pub(in crate::stages::shadows) fn test_allocation(&mut self) -> &mut Atlas {
        &mut self.plan.allocation
    }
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
            plan.scratch.candidates = gathered(&scene);
            plan.allocate();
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
        gather_candidates(scene, true, |_, _, _| Some(1.), &mut candidates);
        candidates
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod moving_tests {
    use super::*;
    use crate::{InstanceState, MaterialOverride};

    /// A device that validates and draws nothing (wgpu's noop backend):
    /// planning reads nothing back.
    fn device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions {
                    enable: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        pollster::block_on(adapter.request_device(&Default::default())).unwrap()
    }

    /// Each face a finished frame of `scene` draws, as its work and the
    /// draws of its moving casters.
    fn frame(plan: &mut Plan, scene: &Scene) -> Vec<(Work, usize)> {
        let frame = ShadowFrame {
            eye: Vec3::ZERO,
            mask: 1,
            time: 0.,
            primary_sun: Default::default(),
            layers: LayerConstants::ALL,
        };
        plan.rank_lights(scene, (Mat4::IDENTITY, Mat4::IDENTITY), true);
        plan.prepare(&mut DrawInstances::default(), scene, frame, true);
        let faces = plan.faces().iter();
        let drawn = faces
            .map(|face| (face.work, face.moving.batch_count()))
            .collect();
        plan.finish();
        drawn
    }

    // Plausible defects: a moving instance that draws nothing (its meshes
    // blended) redrawing the faces its bounds reach, as it moves or stays; a
    // face whose last drawn caster left, or stopped drawing in place, skipped
    // as having nothing to draw, so its shadow stays; or that face copied
    // again every frame after. The oracle is what the atlas must show: a cube
    // at +Z of a point light reaches that one of its faces, so each step
    // needs that face drawn exactly where the shadow in it changes, with the
    // cube's one mesh or, to erase it, with none.
    #[test]
    fn a_face_is_drawn_once_to_erase_a_shadow_and_never_for_a_mover_that_casts_none() {
        let (device, queue) = device();
        let mut scene = Scene::new(&device, &queue);
        scene
            .add_light(
                &device,
                &queue,
                Light {
                    range: 9.,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let cube = crate::test_support::cube();
        let model = scene.add_asset(&device, &queue, cube).unwrap().model;
        let at = |z| InstanceState {
            pose: Mat4::from_scale_rotation_translation(
                Vec3::splat(0.1),
                glam::Quat::IDENTITY,
                Vec3::Z * z,
            ),
            ..InstanceState::new(model)
        };
        let cube = scene
            .add_instance(&device, &queue, at(50.), Mobility::Moving)
            .unwrap();
        let mut plan = Plan::new(2048);
        let first = frame(&mut plan, &scene);
        assert_eq!(first, [(Work::Layer, 0); 6], "every face's first layer");

        let faded = |alpha| {
            Some(MaterialOverride {
                tint: [1.; 3],
                alpha,
                emits_into_gi: true,
                emissive: [0.; 3],
            })
        };
        let (cast, erased) = (&[(Work::Moving, 1)][..], &[(Work::Moving, 0)][..]);
        for (step, z, alpha, expected) in [
            ("enters the face", 2., 1., cast),
            ("stays", 2., 1., &[]),
            ("moves within it", 2.5, 1., cast),
            ("leaves", 50., 1., erased),
            ("is gone", 50., 1., &[]),
            ("enters again", 2., 1., cast),
            ("fades in place", 2., 0.5, erased),
            ("moves faded", 2.5, 0.5, &[]),
            ("leaves faded", 50., 0.5, &[]),
            ("enters faded", 2., 0.5, &[]),
            ("casts again in place", 2., 1., cast),
        ] {
            scene.set_instance(&queue, cube, at(z)).unwrap();
            scene
                .set_instance_material_override(&queue, cube, faded(alpha))
                .unwrap();
            assert_eq!(frame(&mut plan, &scene), expected, "the cube {step}");
        }
    }

    // With zero placed lights, both frame and capture planning skip collecting
    // moving and custom-shader static casters while preserving stats, records,
    // and cache state cleanly.
    #[test]
    fn zero_placed_lights_skips_caster_collection_and_preserves_state() {
        let (device, queue) = device();
        let mut scene = Scene::new(&device, &queue);
        let shader = crate::test_support::add_test_shader(&mut scene);
        let (shaded_ids, _) = crate::test_support::add_static(
            &device,
            &queue,
            &mut scene,
            crate::test_support::cube(),
        );
        crate::test_support::set_shader(&mut scene, &queue, shaded_ids.materials[0], (shader, 0.5));
        let moving_model = scene
            .add_asset(&device, &queue, crate::test_support::cube())
            .unwrap()
            .model;
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState::new(moving_model),
                Mobility::Moving,
            )
            .unwrap();
        // A casting light placed behind the camera frustum so candidates is
        // empty (0 placed) while its record must be marked UNAVAILABLE.
        let light = scene
            .add_light(
                &device,
                &queue,
                Light {
                    position: Vec3::new(0., 0., 100.),
                    range: 5.,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut plan = Plan::new(2048);
        let shadow_frame = ShadowFrame {
            eye: Vec3::ZERO,
            mask: 1,
            time: 0.,
            primary_sun: Default::default(),
            layers: LayerConstants::ALL,
        };
        plan.rank_lights(&scene, (Mat4::IDENTITY, Mat4::IDENTITY), true);
        plan.prepare(&mut DrawInstances::default(), &scene, shadow_frame, true);
        assert!(plan.faces().is_empty());
        assert_eq!(plan.stats.shadowed, 0);
        assert_eq!(plan.stats.unshadowed, 0);
        assert_eq!(
            plan.records()[light.index()],
            LocalShadowRecord::UNAVAILABLE
        );
        assert!(
            plan.scratch.shaded.is_empty() && plan.scratch.moving.is_empty(),
            "zero placements must skip shaded static and moving caster collection"
        );
        plan.finish();

        // Capture with local shadows disabled: 0 placed lights, skips shaded
        // static collection, leaves prior frame stats intact, marks NONE.
        plan.stats.shadowed = 3;
        plan.stats.unshadowed = 1;
        plan.prepare_capture(
            &mut DrawInstances::default(),
            &scene,
            Vec3::ZERO,
            shadow_frame,
            false,
        );
        assert!(plan.faces().is_empty());
        assert_eq!(plan.stats.shadowed, 3);
        assert_eq!(plan.stats.unshadowed, 1);
        assert_eq!(plan.records()[light.index()], LocalShadowRecord::NONE);
        assert!(plan.scratch.shaded.is_empty());

        // Move the light into view: cache and placement resume normally.
        scene
            .set_light(
                &queue,
                light,
                Light {
                    position: Vec3::ZERO,
                    range: 9.,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let drawn = frame(&mut plan, &scene);
        assert_eq!(drawn.len(), 6);
        assert_eq!(plan.stats.shadowed, 1);
        assert_eq!(plan.stats.unshadowed, 0);
        assert!(!plan.scratch.shaded.is_empty());
        assert!(!plan.scratch.moving.is_empty());
    }
}
