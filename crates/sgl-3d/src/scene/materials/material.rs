//! One material: its values, the raster group 2 and ray record it is drawn
//! and traced with, the textures it holds, its users, and what those say of
//! how it draws, moves and casts shadows.
use super::group::Bound;
use super::params::ParamBlock;
use crate::asset::TextureWrap;
use crate::content::identity::ModelId;
use crate::content::material::{AlphaMode, SurfaceMaterial};
use crate::scene::rays::SceneRays;
use crate::shading::material::MaterialUniform;
use std::collections::HashMap;
use std::ops::Range;

/// Whether a frame's visibility mask (all groups when None) enables the
/// visibility group `group`: every bit of it.
pub(crate) fn group_enabled(group: u32, mask: Option<u32>) -> bool {
    mask.is_none_or(|mask| group & mask == group)
}

pub(crate) struct Material {
    pub values: SurfaceMaterial,
    /// Retained source for re-enabling detail after releasing its GPU image.
    pub(super) detail_image: Option<std::sync::Arc<crate::scene::textures::DetailImage>>,
    /// The wrapping of the normal map it was added with, which normal
    /// layers' validation reads; none without one.
    pub(super) normal_wrap: Option<[TextureWrap; 2]>,
    /// Group 2.
    pub group: wgpu::BindGroup,
    /// What group 2 binds besides its buffers: its maps in effect.
    pub(super) bound: Bound,
    pub(super) buffer: wgpu::Buffer,
    /// Group 2's `material_bindings`: its binding flags, which `sync_frames`
    /// writes, and its map bindings' transforms.
    pub(super) bindings: wgpu::Buffer,
    /// Its binding flags as last written (`MATERIAL_BINDING_*`), in group
    /// 2's `material_bindings` and its ray record alike.
    pub(super) flags: u32,
    pub(super) casts_directional_shadow: bool,
    /// Its distinct textures.
    pub(super) textures: Vec<usize>,
    /// Its record in the ray source.
    pub(super) record: Range<u32>,
    /// Its use list: the models whose meshes are drawn with it, each with
    /// how many of its meshes are.
    pub users: HashMap<ModelId, u32>,
    /// Meshes drawn with it, model meshes and their levels of detail alike,
    /// without authored tangent frames.
    pub untangented: u32,
    /// Its shader's parameter blocks, while it has a shader.
    pub(super) params: Option<ParamBlock>,
    /// Changes when its parameter block does (`Scene::set_shader_parameters`),
    /// so the local-light shadow faces its casters reach redraw.
    pub parameters: u64,
    /// HDR ray-emission range start currently written into its ray record,
    /// or None when the record holds its authored emission map.
    pub(crate) ray_emission_map: Option<u32>,
}

impl Material {
    /// M-23 covers even samples missed by jitter on the edit frame.
    /// Plain unlit draws only see the film's diffuse darkening. A metallic
    /// map can leave dielectric texels even with a factor of one.
    pub(super) fn modifier_shading_changed(&self, next: &SurfaceMaterial) -> bool {
        let effective = |v: &SurfaceMaterial| {
            let full = !v.unlit || v.shader.is_some();
            let detail = v.active_detail().filter(|_| full);
            let wet = v
                .active_wetness()
                .filter(|w| full || w.porosity > 0.)
                .filter(|_| {
                    v.metallic < 1.
                        || self
                            .bound
                            .maps
                            .get(super::MaterialMap::MetallicRoughness)
                            .is_some()
                })
                .map(|film| (film, v.metallic));
            (detail, wet)
        };
        effective(&self.values) != effective(next)
    }

    /// Its record in the ray source.
    pub fn word(&self) -> u32 {
        self.record.start
    }

    /// Writes its binding flags to group 2 and its ray record.
    pub(super) fn write_flags(&mut self, queue: &wgpu::Queue, rays: &SceneRays, flags: u32) {
        self.flags = flags;
        crate::counters::write_buffer(queue, &self.bindings, 0, bytemuck::bytes_of(&flags));
        rays.write_flags(queue, self.word(), flags);
    }

    /// Whether the frame's visibility mask (all groups when None) enables
    /// its visibility group.
    pub fn enabled(&self, mask: Option<u32>) -> bool {
        group_enabled(self.values.visibility_group, mask)
    }

    /// Its values as the shaders read them, with its maps in effect.
    pub(super) fn uniform(&self) -> MaterialUniform {
        MaterialUniform::new(
            &self.values,
            self.bound.maps.maps(),
            &self.bound.samplers,
            &self.bound.uvs,
        )
    }

    /// The map bindings that sample its meshes' second UV set, and those
    /// that sample through a transform (`Variant::uv1`,
    /// `Variant::transformed`).
    pub fn map_uvs(&self) -> (u32, u32) {
        (self.bound.uvs.uv1(), self.bound.uvs.transformed())
    }

    /// Whether raster samples one of its maps in the shader, in a state
    /// other than the one group 2's sampler binds
    /// (`Variant::shader_sampled`).
    pub fn shader_sampled(&self) -> u32 {
        self.bound.samplers.shader_sampled()
    }

    /// Whether the ray material samples an emission image. Other maps
    /// do not vary a lit surface's emitted radiance on a GI hit.
    pub fn has_emission_map(&self) -> bool {
        self.bound
            .maps
            .get(crate::shading::bind::group2::MaterialMap::Emission)
            .is_some()
    }

    /// Whether an occlusion map of its own or a specular or specular colour
    /// map is in effect (`Variant::occlusion_specular`).
    pub fn occlusion_specular(&self) -> bool {
        self.bound.maps.occlusion_specular()
    }

    /// The parameter block and vertex inputs start together whenever
    /// this material gains or changes its shader.
    pub fn has_shader_history(&self) -> bool {
        self.params.as_ref().is_some_and(ParamBlock::committed)
    }

    /// Whether its shader's parameter block differs from the last
    /// submitted frame's; false without a shader.
    pub fn parameters_changed(&self) -> bool {
        self.params.as_ref().is_some_and(ParamBlock::changed)
    }

    /// Whether its record's shading changes with the frame's time
    /// (`MaterialUniform::surface_moves`), as rays see it too.
    pub fn record_moves(&self) -> bool {
        self.uniform().surface_moves()
    }

    /// Animated evaluated inputs that a masked shader may use for coverage,
    /// even when the game's function never reads a time context field.
    pub fn coverage_moves(&self) -> bool {
        matches!(self.values.alpha, AlphaMode::Mask { .. }) && self.uniform().normal_layers_move()
    }

    /// How far its shader moves a vertex, in its meshes' units; 0 without
    /// one.
    pub fn displacement_bound(&self) -> f32 {
        self.values
            .shader
            .map_or(0., |shader| shader.displacement_bound)
    }

    /// Whether its meshes cast local-light shadows under `mask` (all
    /// groups when None): those of every material but a blended one, which
    /// no shadow draws, in an enabled visibility group.
    pub fn casts_local_shadow(&self, mask: Option<u32>) -> bool {
        !self.values.blended() && self.enabled(mask)
    }

    /// Whether its shader may change what its casters cast with its
    /// parameters, the frame's time or an instance's data: it casts
    /// local-light shadows, and its vertex function moves vertices (a
    /// displacement bound above 0) or its surface function sets a masked
    /// caster's coverage.
    pub fn shader_casts(&self) -> bool {
        self.casts_local_shadow(None)
            && self.values.shader.is_some_and(|shader| {
                shader.displacement_bound > 0.
                    || matches!(self.values.alpha, AlphaMode::Mask { .. })
            })
    }

    /// Visibility and explicit casting are independent caller policies.
    pub fn casts_directional_shadow(&self, mask: u32) -> bool {
        self.casts_directional_shadow && self.enabled(Some(mask))
    }

    /// Whether it casts the directional shadow where its group is enabled.
    pub fn casts_directional_shadows(&self) -> bool {
        self.casts_directional_shadow
    }
    pub fn shader_params(&self) -> &wgpu::Buffer {
        &self.params.as_ref().unwrap().current
    }

    /// Group 2's values uniform.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}
