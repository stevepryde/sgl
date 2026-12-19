//! Shadows: the directional light's shadow cascades and the local-light
//! shadow atlas, drawn from draw lists of the views they prepare. The
//! ray-traced shadow stage (`traced`) and the contact shadow stage
//! (`contact`) are stages of their own, which run between the opaque stage's
//! depth parts and its lighting part (ray-traced shadows in its two-pass
//! form, contact shadows in either form).
//!
//! Reads: the cascade views and their draw lists (`FrameViews`), the scene's
//! lights and instances, group 0's shadow groups, the geometry pipelines.
//! Writes: its own depth maps and the lights' shadow records, which
//! `FrameBindings` lends to lit group 0 through [`ShadowMaps`].
//! Honours: the frame's directional shadow cascades, the effective local
//! lights, the shadow maps the frame reads (`Effective::shadow_maps`) and
//! the shadow quality's map sizes.
//! Timing groups: `directional shadow cascade 0` to `3`, `local shadow
//! layers`, `local shadows`, `probe refresh shadows`.
pub(crate) mod contact;
pub(crate) mod directional;
pub(crate) mod local;
pub(crate) mod traced;

use crate::settings::ShadowQuality;
use crate::view::bindings::ShadowMaps;
use crate::view::frame::FrameContext;

/// Extra depth inputs for a cascade or a local frame face. Its ordinary
/// key already owns the visibility mask and material caster revision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScatterKey {
    population: u64,
    eye: Option<[u32; 3]>,
    time: Option<u64>,
    sun: Option<[u32; 6]>,
    parameters: u64,
}

fn scatter_key(
    scene: &crate::Scene,
    frame: local::ShadowFrame,
    directional: bool,
    mut reaches: impl FnMut([glam::Vec3; 2]) -> bool,
) -> Option<ScatterKey> {
    let mut key = None;
    for (_, p) in scene.scatter.iter().filter(|(_, p)| p.casts) {
        for mesh in &scene.drawn_model(p.model).meshes {
            let m = scene.drawn_material(mesh.material);
            if !mesh.scatter_drawable()
                || !(if directional {
                    m.casts_directional_shadow(frame.mask)
                } else {
                    m.casts_local_shadow(Some(frame.mask))
                })
            {
                continue;
            }
            let radius = scene.scatter_radius(mesh, m.values);
            if !p.chunks.iter().any(|c| reaches(c.bounds(radius))) {
                continue;
            }
            let k = key.get_or_insert_with(ScatterKey::default);
            k.population = scene.scatter_casters;
            if p.fades {
                k.eye = Some(frame.eye.to_array().map(f32::to_bits));
            }
            if let Some(inputs) = scene.material_caster_shading(m) {
                if inputs.reads_time {
                    k.time = Some(frame.time.to_bits());
                }
                if inputs.reads_sun {
                    k.sun = Some(frame.primary_sun.bits());
                }
                k.parameters = k.parameters.max(inputs.parameters);
            }
        }
    }
    key
}

pub(crate) struct Shadows {
    pub directional: directional::Directional,
    pub local: local::Local,
    sampler: wgpu::Sampler,
}

impl Shadows {
    /// Maps of `quality`'s sizes.
    pub fn new(device: &wgpu::Device, quality: ShadowQuality) -> Self {
        Self {
            directional: directional::Directional::new(device, quality.cascade_size()),
            local: local::Local::new(device, quality.atlas_size()),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("shadow comparison"),
                compare: Some(wgpu::CompareFunction::GreaterEqual),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    /// Reallocates the cascades if `quality` changes their size, and
    /// releases the local atlases if it changes theirs: the next frame that
    /// places a local shadow creates them, and places and draws every
    /// shadow anew. Cheap when nothing changed.
    pub fn resize(&mut self, device: &wgpu::Device, quality: ShadowQuality) {
        if self.directional.size() != quality.cascade_size() {
            self.directional = directional::Directional::new(device, quality.cascade_size());
        }
        self.local.resize(quality.atlas_size());
    }

    /// Releases the maps while the view renders nothing (a planar
    /// reflector's kept reflected view): the cascades shrink to one texel
    /// and the local atlases are dropped, and the next frame's `resize`
    /// makes the cascades again and the next placed shadow the atlases.
    pub fn release(&mut self, device: &wgpu::Device) {
        self.directional = directional::Directional::new(device, 1);
        self.local.release();
    }

    /// The maps, records and sampler to lend to group 0.
    pub fn maps(&self) -> ShadowMaps {
        ShadowMaps {
            directional: self.directional.array.clone(),
            local_atlas: self.local.atlas().clone(),
            local_layers: self.local.layers().clone(),
            local_records: self.local.records.clone(),
            sampler: self.sampler.clone(),
        }
    }

    /// The camera's directional shadow cascades, when the frame has them
    /// and something reads them.
    pub fn encode_directional(&self, ctx: &mut FrameContext<'_>) {
        self.directional.encode(ctx);
    }

    /// The local-light shadow faces whose content changed.
    pub fn encode_local(&mut self, ctx: &mut FrameContext<'_>) {
        self.local.encode(ctx);
    }
}
