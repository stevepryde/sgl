//! Exact per-layer cache for directional shadow cascades (`Directional`).
//!
//! Each cascade layer in `Directional`'s depth array is reusable across frames
//! only when every input that affects its recorded depth is identical: scene
//! identity, render-origin generation, map size, exact IEEE-754 projection
//! bits, visibility mask, material caster revision, diagnostic map switches,
//! intersecting static edits, intersecting static shader state, and absence of
//! intersecting moving/deforming or render-texture-masked casters.
//!
//! Follows the F-4 commit contract (`local/cache.rs`): a real redraw clears
//! its physical layer's committed key immediately (because an abandoned
//! submission may still overwrite the single-buffered depth layer) and stages
//! the new key until `finish_frame`. A disabled frame retires committed layers
//! only on `finish_frame`. Planning passes never mutate committed state.
use crate::content::material::AlphaMode;
use crate::shading::culling::CullView;
use crate::stages::shadows::local::ShadowFrame;
use crate::view::CascadeWork;
use crate::view::cascades::MAX_SHADOW_CASCADES;
use crate::view::culling::{posed_reaches, world_reaches};
use crate::view::pipelines::LayerConstants;
use crate::{Mobility, Scene};
use glam::{Mat4, Vec4};

/// Combined state of static casters with custom shaders reaching a layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ShadingKey {
    time_bits: Option<u64>,
    sun_bits: Option<[u32; 6]>,
    parameters: u64,
}

impl ShadingKey {
    fn merge(&mut self, time_bits: Option<u64>, sun_bits: Option<[u32; 6]>, parameters: u64) {
        if self.time_bits.is_none() {
            self.time_bits = time_bits;
        }
        if self.sun_bits.is_none() {
            self.sun_bits = sun_bits;
        }
        self.parameters = self.parameters.max(parameters);
    }
}

/// Complete description of the depth recorded in one cascade layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayerKey {
    scene: u64,
    origin_revision: u64,
    map_size: u32,
    projection: [u32; 16],
    visibility_mask: u32,
    casters: u64,
    maps: LayerConstants,
    shading: ShadingKey,
    scatter: Option<super::super::ScatterKey>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PendingKind {
    #[default]
    None,
    /// A frame without directional shadow readers: retire committed state on finish.
    Retire,
    /// A frame that evaluated directional cascades.
    Frame,
}

#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    kind: PendingKind,
    scene: u64,
    examined: u64,
    layers: [Option<LayerKey>; MAX_SHADOW_CASCADES],
}

/// Per-layer directional shadow cache owned by `Directional`.
#[derive(Default)]
pub(super) struct Cache {
    committed: [Option<LayerKey>; MAX_SHADOW_CASCADES],
    examined_scene: Option<u64>,
    examined_finished: Option<u64>,
    pending: Pending,
}

impl Cache {
    /// Immediately invalidates all layers (e.g. after a real probe capture
    /// overwrites the directional depth array).
    pub fn invalidate_all(&mut self) {
        self.committed = [None; MAX_SHADOW_CASCADES];
        self.examined_scene = None;
        self.examined_finished = None;
        self.pending.kind = PendingKind::None;
    }

    /// Commits the pending frame's cache state once the frame finishes (F-4).
    pub fn finish(&mut self) {
        match std::mem::take(&mut self.pending.kind) {
            PendingKind::None => {}
            PendingKind::Retire => {
                self.committed = [None; MAX_SHADOW_CASCADES];
                self.examined_scene = None;
                self.examined_finished = None;
            }
            PendingKind::Frame => {
                self.committed = self.pending.layers;
                self.examined_scene = Some(self.pending.scene);
                self.examined_finished = Some(self.pending.examined);
            }
        }
    }

    /// Plans work for each cascade layer `0..cascades.len()`, reusing the
    /// caller's precomputed `culls` so frustum planes are built only once.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &mut self,
        scene: &Scene,
        map_size: u32,
        cascades: &[Mat4],
        culls: &[CullView],
        frame: ShadowFrame,
        readers: bool,
        planning: bool,
    ) -> [CascadeWork; MAX_SHADOW_CASCADES] {
        let count = cascades.len().min(MAX_SHADOW_CASCADES);
        if planning {
            let mut work = [CascadeWork::Unused; MAX_SHADOW_CASCADES];
            if readers {
                work[..count].fill(CascadeWork::Draw);
            }
            return work;
        }
        // Drop any staged state from a prior unfinished render.
        self.pending.kind = PendingKind::None;
        if !readers || count == 0 {
            self.pending.kind = PendingKind::Retire;
            return [CascadeWork::Unused; MAX_SHADOW_CASCADES];
        }

        let now_finished = scene.static_edits.finished();
        let continuous = self.examined_scene == Some(scene.id)
            && self
                .examined_finished
                .is_some_and(|prev| prev + 1 >= now_finished);

        // Extract each active cascade's 5 conservative frustum planes (no near plane).
        let mut planes = [[Vec4::ZERO; 5]; MAX_SHADOW_CASCADES];
        let mut errors = [[Vec4::ZERO; 5]; MAX_SHADOW_CASCADES];
        for (layer, cull) in culls[..count].iter().enumerate() {
            planes[layer] = std::array::from_fn(|i| Vec4::from_array(cull.planes[i]));
            errors[layer] = std::array::from_fn(|i| Vec4::from_array(cull.plane_errors[i]));
        }

        // Static edits since the last finished frame.
        let mut dirty_static = [false; MAX_SHADOW_CASCADES];
        if continuous {
            if scene.static_edits.has_unbounded() {
                dirty_static[..count].fill(true);
            } else {
                let pending_edits = scene.static_edits.pending();
                if !pending_edits.is_empty() {
                    for layer in 0..count {
                        if self.committed[layer].is_some()
                            && pending_edits.iter().any(|&bounds| {
                                world_reaches(bounds, &planes[layer], &errors[layer])
                            })
                        {
                            dirty_static[layer] = true;
                        }
                    }
                }
            }
        }

        // Moving (including all deforming) directional casters: any layer
        // reached by a live moving directional caster is uncacheable so it
        // redraws while moving and redraws once cleanly after departure.
        let mut has_mover = [false; MAX_SHADOW_CASCADES];
        for &id in &scene.instances.moving {
            if has_mover[..count].iter().all(|&m| m) {
                break;
            }
            let instance = scene
                .instances
                .slots
                .get(id)
                .expect("a live moving instance");
            if !instance.state.capture_visible {
                continue;
            }
            let model = scene.drawn_model(instance.state.model);
            let casts = model.meshes.iter().any(|mesh| {
                let material = scene.drawn_material(mesh.material);
                !instance.draws_blended(&material.values)
                    && material.casts_directional_shadow(frame.mask)
            });
            if !casts {
                continue;
            }
            let bounds = scene.caster_bounds(instance, model);
            for layer in 0..count {
                if !has_mover[layer]
                    && posed_reaches(bounds, instance.state.pose, &planes[layer], &errors[layer])
                {
                    has_mover[layer] = true;
                }
            }
        }

        // Static casters whose custom shaders may move vertices or change masked
        // coverage (including conservative redraw for render-texture-backed masks).
        let mut layer_shading = [ShadingKey::default(); MAX_SHADOW_CASCADES];
        let mut has_rt_masked = [false; MAX_SHADOW_CASCADES];
        if scene.materials.shader_casts() {
            let time_bits = frame.time.to_bits();
            let sun_bits = frame.primary_sun.bits();
            for (_, instance) in scene.instances.slots.iter() {
                if instance.mobility != Mobility::Static || !instance.state.capture_visible {
                    continue;
                }
                let model = scene.drawn_model(instance.state.model);
                let mut any_shaded = false;
                let mut reads_time = false;
                let mut reads_sun = false;
                let mut parameters = 0u64;
                let mut rt_masked = false;
                for mesh in &model.meshes {
                    let material = scene.drawn_material(mesh.material);
                    if instance.draws_blended(&material.values)
                        || !material.casts_directional_shadow(frame.mask)
                    {
                        continue;
                    }
                    let Some(caster) = scene.material_caster_shading(material) else {
                        continue;
                    };
                    any_shaded = true;
                    if matches!(material.values.alpha, AlphaMode::Mask { .. })
                        && material.values.emission_render_texture.is_some()
                    {
                        rt_masked = true;
                    }
                    reads_time |= caster.reads_time;
                    reads_sun |= caster.reads_sun;
                    parameters = parameters.max(caster.parameters);
                }
                if !any_shaded {
                    continue;
                }
                let bounds = scene.shaded_bounds(model);
                for layer in 0..count {
                    if posed_reaches(bounds, instance.state.pose, &planes[layer], &errors[layer]) {
                        if rt_masked {
                            has_rt_masked[layer] = true;
                        } else {
                            layer_shading[layer].merge(
                                reads_time.then_some(time_bits),
                                reads_sun.then_some(sun_bits),
                                parameters,
                            );
                        }
                    }
                }
            }
        }

        let mut work = [CascadeWork::Unused; MAX_SHADOW_CASCADES];
        let mut pending_layers = [None; MAX_SHADOW_CASCADES];
        let maps = frame.layers.material_maps();
        for (layer, &clip_from_world) in cascades[..count].iter().enumerate() {
            let cols = clip_from_world.to_cols_array();
            let finite = cols.iter().all(|v| v.is_finite());
            let key = (finite && !has_mover[layer] && !has_rt_masked[layer]).then(|| LayerKey {
                scene: scene.id,
                origin_revision: scene.origin_revision(),
                map_size,
                projection: cols.map(f32::to_bits),
                visibility_mask: frame.mask,
                casters: scene.materials.casters,
                maps,
                shading: layer_shading[layer],
                scatter: super::super::scatter_key(scene, frame, true, |bounds| {
                    world_reaches(bounds, &planes[layer], &errors[layer])
                }),
            });
            let hit =
                continuous && !dirty_static[layer] && key.is_some() && self.committed[layer] == key;
            if hit {
                work[layer] = CascadeWork::Reuse;
                pending_layers[layer] = key;
            } else {
                work[layer] = CascadeWork::Draw;
                // A real redraw overwrites the physical depth layer, so its
                // prior committed contents cannot be trusted if abandoned.
                self.committed[layer] = None;
                pending_layers[layer] = key;
            }
        }
        self.pending = Pending {
            kind: PendingKind::Frame,
            scene: scene.id,
            examined: now_finished,
            layers: pending_layers,
        };
        work
    }
}
