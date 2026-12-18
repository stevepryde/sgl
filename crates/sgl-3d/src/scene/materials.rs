//! The scene's materials: each one's values, raster group 2 (values, maps,
//! sampler and map coordinates) and record in the ray
//! source, and the textures they share. A material's own state is
//! `material`'s, the features they hold `counts`', the checks they pass
//! `validate`'s, and the `Scene` operations that add, read, edit and remove
//! them `edits`'.
use super::planar_reflectors::PlanarReflectors;
use super::rays::SceneRays;
use super::render_textures::RenderTextures;
use super::shaders::Shaders;
use super::slots::Slots;
use super::textures::{self, Textures};
use super::{SceneError, buffer};
use crate::asset::{Image, Material as AuthoredMaterial};
use crate::content::identity::{MaterialId, RenderTextureId};
use crate::content::material::SurfaceMaterial;
use crate::shading::bind::group2::MaterialMap;
use crate::shading::map_uvs::{
    MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW, MATERIAL_BINDING_VERTEX_FRAMES, MaterialBindings,
};
use crate::shading::material::MaterialUniform;
pub(crate) use counts::Counts;
use group::{Bound, Groups};
use maps::{InEffect, normal_wrap};
pub(crate) use material::{Material, group_enabled};
use params::ParamBlock;
use std::collections::HashMap;
#[cfg(any(test, feature = "diagnostics"))]
use std::ops::Range;
use validate::{validate_authored, validate_references, validate_values};

pub(crate) struct Materials {
    pub slots: Slots<MaterialId, Material>,
    /// Changes when an edit changes what casters draw
    /// (`SurfaceMaterial::draws_other_geometry`).
    pub casters: u64,
    /// How many of them have each feature the frame turns on for one.
    pub counts: Counts,
    textures: Textures,
    groups: Groups,
    /// The materials whose meshes' vertex frames may have changed since
    /// `sync_frames` last ran, repeats and removed ones among them, so it
    /// walks only those.
    reframed: Vec<MaterialId>,
    /// The materials whose shader parameter block a frame prepares and
    /// commits, each once, removed ones among them until a finished frame
    /// drops them: those whose block changed since it last settled.
    moving_params: Vec<MaterialId>,
}

impl Materials {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            slots: Slots::default(),
            casters: 0,
            counts: Counts::default(),
            textures: Textures::new(device),
            groups: Groups::new(device, queue),
            reframed: Vec::new(),
            moving_params: Vec::new(),
        }
    }

    /// Material `id`'s meshes' vertex frames may have changed
    /// (`Material::untangented`): the next `sync_frames` looks at it.
    pub fn reframe(&mut self, id: MaterialId) {
        self.reframed.push(id);
    }

    /// Material `id`'s parameter block changed: frames prepare and commit
    /// it until it settles.
    fn move_params(&mut self, id: MaterialId) {
        if !self.moving_params.contains(&id) {
            self.moving_params.push(id);
        }
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.groups.device
    }

    /// The device's binding tier, which a shader's programs are validated
    /// for.
    pub fn tier(&self) -> crate::shading::bind::BindingTier {
        self.groups.tier
    }

    /// Whether a material's shader may change what its casters cast
    /// (`Material::shader_casts`).
    pub fn shader_casts(&self) -> bool {
        self.slots
            .iter()
            .any(|(_, material)| material.shader_casts())
    }

    /// `id`'s parameter block of its shader's size becomes `bytes`, which
    /// changes its parameter revision where it differs.
    pub fn set_parameters(&mut self, queue: &wgpu::Queue, id: MaterialId, bytes: &[u8]) {
        let material = self.slots.get_mut(id).expect("a live material");
        let changed = material
            .params
            .as_mut()
            .expect("a material with a shader")
            .set(queue, bytes);
        if changed {
            material.parameters = super::next_generation();
            self.move_params(id);
        }
    }

    /// Before a frame: each shader parameter block's last submitted copy is
    /// uploaded where it changed, and the block the frame draws recorded;
    /// and the materials' frames synchronised (`sync_frames`).
    pub fn prepare_frame(&mut self, queue: &wgpu::Queue, rays: &SceneRays) {
        for &id in &self.moving_params {
            if let Some(params) = self.slots.get_mut(id).and_then(|m| m.params.as_mut()) {
                params.prepare_frame(queue);
            }
        }
        self.sync_frames(queue, rays);
    }

    /// Before anything draws or traces the materials (a frame, a probe
    /// capture): each material whose meshes gained their first mesh without
    /// a vertex frame, or lost their last, since takes the derivative frames
    /// or leaves them (`MATERIAL_BINDING_VERTEX_FRAMES`).
    pub fn sync_frames(&mut self, queue: &wgpu::Queue, rays: &SceneRays) {
        for id in self.reframed.drain(..) {
            let Some(material) = self.slots.get_mut(id) else {
                continue;
            };
            let flags = if material.untangented == 0 {
                material.flags | MATERIAL_BINDING_VERTEX_FRAMES
            } else {
                material.flags & !MATERIAL_BINDING_VERTEX_FRAMES
            };
            if flags != material.flags {
                material.write_flags(queue, rays, flags);
                self.casters = super::next_generation();
            }
        }
    }

    /// Commits a submitted frame: each shader parameter block as the frame
    /// drew it becomes the one its next frame's motion is measured from.
    pub fn finish_frame(&mut self) {
        let slots = &mut self.slots;
        self.moving_params.retain(|&id| {
            let Some(params) = slots.get_mut(id).and_then(|m| m.params.as_mut()) else {
                return false;
            };
            params.finish_frame();
            !params.settled()
        });
    }

    /// The textures whose mip chains the mip chain stage has yet to build.
    pub fn chains(&mut self) -> &mut textures::Chains {
        &mut self.textures.chains
    }

    pub(super) fn authored_emission(&self, id: MaterialId) -> u32 {
        self.get(id)
            .unwrap()
            .bound
            .maps
            .get(MaterialMap::Emission)
            .map_or(0, |index| self.textures.get(index).ray.start)
    }

    /// Group 2 shared by all the scene's tracing passes.
    pub fn ray_maps(&self) -> Option<&wgpu::BindGroup> {
        self.textures
            .ray_maps(&self.groups.device, &self.groups.fallback)
    }

    /// The texture at `index`.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn texture(&self, index: usize) -> &textures::Texture {
        self.textures.get(index)
    }

    pub fn get(&self, id: MaterialId) -> Result<&Material, SceneError> {
        self.slots.get(id).ok_or(SceneError::UnknownMaterial)
    }

    pub fn get_mut(&mut self, id: MaterialId) -> Result<&mut Material, SceneError> {
        self.slots.get_mut(id).ok_or(SceneError::UnknownMaterial)
    }

    /// The texture `id`'s `map` samples, as colour or data as the map
    /// samples it, and the words of its image's record in the ray source
    /// (none without ray data), if it has the map.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn map_texture(
        &self,
        id: MaterialId,
        map: MaterialMap,
    ) -> Result<Option<(&wgpu::Texture, Range<u32>)>, SceneError> {
        Ok(self.get(id)?.bound.maps.get(map).map(|index| {
            let texture = self.textures.get(index);
            let view = if map.binding().colour {
                &texture.color
            } else {
                &texture.data
            };
            let view = view.as_ref().expect("a map's texture is made for its use");
            (view.texture(), texture.ray.clone())
        }))
    }

    /// Adds `materials`, whose texture indices index `images`, sharing the
    /// textures they use. On failure nothing remains added. An added
    /// material has no shader: a game names one with `set`.
    pub fn add(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        materials: &[AuthoredMaterial],
        images: &[Image],
    ) -> Result<Vec<MaterialId>, SceneError> {
        validate_authored(device, materials, images)?;
        let in_effect: Vec<_> = materials
            .iter()
            .map(|material| InEffect::of(material, self.groups.tier))
            .collect();
        // How each image a map in effect samples is sampled: as colour, as
        // data.
        let mut uses = vec![[false; 2]; images.len()];
        for (index, colour) in in_effect.iter().flat_map(InEffect::images) {
            uses[index][usize::from(!colour)] = true;
        }
        for (image, &use_as) in images.iter().zip(&uses) {
            textures::validate_uses(device, image, use_as)?;
            if use_as != [false; 2] && rays.ray_data() == super::RayData::Enabled {
                textures::validate_cpu_texels(image)?;
            }
        }
        let mut uploaded = vec![None; images.len()];
        let mut added = Vec::new();
        let result = self.upload(
            device,
            queue,
            rays,
            (materials, &in_effect, images),
            &uses,
            (&mut uploaded, &mut added),
        );
        if result.is_err() {
            for &id in &added {
                self.remove(rays, id)
                    .expect("a material just added has no users");
            }
        }
        // Textures no material took are freed now.
        for texture in uploaded.into_iter().flatten() {
            self.textures.free_unused(rays, texture);
        }
        result.map(|()| added)
    }

    /// Uploads the used images into `uploaded`, then adds each material
    /// with its maps in effect into `added`, stopping at the first failure.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        (materials, in_effect, images): (&[AuthoredMaterial], &[InEffect], &[Image]),
        uses: &[[bool; 2]],
        (uploaded, added): (&mut [Option<usize>], &mut Vec<MaterialId>),
    ) -> Result<(), SceneError> {
        for (index, (image, &use_as)) in images.iter().zip(uses).enumerate() {
            if use_as != [false; 2] {
                uploaded[index] = Some(self.textures.add(device, queue, rays, image, use_as)?);
            }
        }
        let mut details = HashMap::new();
        for (material, &maps) in materials.iter().zip(in_effect) {
            let detail = material.detail_image.map(|i| {
                details
                    .entry(i)
                    .or_insert_with(|| std::sync::Arc::new(textures::DetailImage::new(&images[i])))
                    .clone()
            });
            let maps = maps.map(|index| uploaded[index].expect("a map in effect is uploaded"));
            added.push(self.add_one(device, queue, rays, material, maps, detail)?);
        }
        Ok(())
    }

    /// Adds `material` with `maps`, its maps in effect as texture indices.
    fn add_one(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rays: &mut SceneRays,
        material: &AuthoredMaterial,
        maps: InEffect,
        detail_image: Option<std::sync::Arc<textures::DetailImage>>,
    ) -> Result<MaterialId, SceneError> {
        let values = SurfaceMaterial::authored(material);
        let samplers = maps.samplers();
        let uvs = maps.uvs();
        let uniform = MaterialUniform::new(&values, maps.maps(), &samplers, &uvs);
        let more_maps = crate::shading::material::more_maps(&samplers, &uvs);
        // What it is added with and no edit changes: whether it casts the
        // directional shadow, which rays read in its record.
        let flags = if material.casts_directional_shadow {
            0
        } else {
            MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW
        };
        let record = rays.add_material(
            device,
            queue,
            (&uniform, flags),
            maps.ray_textures(|texture| self.textures.get(texture).ray.start),
            (more_maps, &uvs),
        )?;
        let values_buffer = buffer(
            device,
            "material",
            bytemuck::bytes_of(&uniform),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let bindings = buffer(
            device,
            "material bindings",
            bytemuck::bytes_of(&MaterialBindings {
                flags,
                more_maps,
                padding: [0; 2],
                map_uvs: *uvs.rows(),
            }),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let mut bound = Bound {
            maps,
            samplers,
            uvs,
            modifiers: None,
        };
        bound.set_modifiers(
            device,
            queue,
            &mut self.textures,
            detail_image.as_deref(),
            &values,
        );
        let group = self.groups.group(
            device,
            &self.textures,
            &bound,
            [&values_buffer, &bindings],
            None,
            None,
        );
        let mut distinct: Vec<usize> = maps.images().map(|(texture, _)| texture).collect();
        distinct.sort_unstable();
        distinct.dedup();
        for &texture in &distinct {
            self.textures.use_texture(texture);
        }
        self.counts.count(&values, uniform.surface_moves(), 1);
        self.counts.count_maps(maps.occlusion_specular(), 1);
        let id = self.slots.insert(Material {
            values,
            detail_image,
            normal_wrap: normal_wrap(material),
            group,
            bound,
            buffer: values_buffer,
            bindings,
            casts_directional_shadow: material.casts_directional_shadow,
            textures: distinct,
            record,
            users: HashMap::new(),
            untangented: 0,
            flags,
            parameters: 0,
            params: None,
            ray_emission_map: None,
        });
        // Its vertex frames follow its meshes from the next frame.
        self.reframe(id);
        Ok(id)
    }

    /// Samples every material's maps with at most `anisotropy` anisotropic
    /// samples (`anisotropy_clamp`), remaking their groups when it changes.
    pub fn set_anisotropy(
        &mut self,
        device: &wgpu::Device,
        render_textures: &RenderTextures,
        anisotropy: u16,
    ) {
        if !self.groups.set_anisotropy(anisotropy) {
            return;
        }
        self.casters = super::next_generation();
        self.regroup(device, render_textures, |_| true);
    }

    /// Remakes group 2 of the materials that name `id`, a render texture
    /// whose GPU texture was replaced.
    pub fn rebind_render_texture(
        &mut self,
        device: &wgpu::Device,
        render_textures: &RenderTextures,
        id: RenderTextureId,
    ) {
        self.regroup(device, render_textures, |material| {
            material.values.emission_render_texture == Some(id)
        });
    }

    /// Remakes group 2 of each material `which` selects.
    fn regroup(
        &mut self,
        device: &wgpu::Device,
        render_textures: &RenderTextures,
        which: impl Fn(&Material) -> bool,
    ) {
        let remade: Vec<_> = self
            .slots
            .iter()
            .filter(|(_, material)| which(material))
            .map(|(id, material)| {
                let group = self
                    .groups
                    .of(device, &self.textures, render_textures, material);
                (id, group)
            })
            .collect();
        for (id, group) in remade {
            self.slots.get_mut(id).expect("a live material").group = group;
        }
    }

    /// Whether material `id` may take `values` (`set`).
    pub fn validate_edit(
        &self,
        references: (&Shaders, &RenderTextures, &PlanarReflectors),
        id: MaterialId,
        values: &SurfaceMaterial,
    ) -> Result<(), SceneError> {
        validate_references(values, references)?;
        let material = self.slots.get(id).ok_or(SceneError::UnknownMaterial)?;
        if values.micro_detail.is_some() && material.detail_image.is_none() {
            return Err(SceneError::MissingImage);
        }
        use crate::shading::material::Modifiers;
        let modifiers = Modifiers::of(values);
        if modifiers != Default::default()
            && let Some(shader) = values.shader
            && (modifiers != Modifiers::of(&material.values)
                || material.values.shader.map(|s| s.shader) != Some(shader.shader))
            && let Some(inputs) = &references.0.get(shader.shader)?.inputs
        {
            inputs.check_modifiers(&self.device().limits(), modifiers)?;
        }
        validate_values(values, material.untangented, material.normal_wrap)
    }

    /// Replaces a material's values in raster and the ray source at once;
    /// one whose shader changes takes zero parameter blocks of its new
    /// shader's size, in a group 2 that binds them, and one whose render
    /// texture changes a group 2 that binds it.
    pub fn set(
        &mut self,
        queue: &wgpu::Queue,
        (rays, shaders, render_textures, planar_reflectors): (
            &SceneRays,
            &Shaders,
            &RenderTextures,
            &PlanarReflectors,
        ),
        id: MaterialId,
        values: SurfaceMaterial,
    ) -> Result<(), SceneError> {
        self.validate_edit((shaders, render_textures, planar_reflectors), id, &values)?;
        let material = self.slots.get_mut(id).ok_or(SceneError::UnknownMaterial)?;
        if material.values != values {
            if material.values.draws_other_geometry(&values) {
                self.casters = super::next_generation();
            }
            let old = (material.values, material.record_moves());
            material.values = values;
            let uniform = material.uniform();
            crate::counters::write_buffer(queue, &material.buffer, 0, bytemuck::bytes_of(&uniform));
            let mut ray = uniform;
            if let Some(cutoff) = values.blend_ray_mask() {
                use crate::shading::material::{MATERIAL_ALPHA_BLEND, MATERIAL_ALPHA_MASK};
                ray.flags = (ray.flags & !MATERIAL_ALPHA_BLEND) | MATERIAL_ALPHA_MASK;
                ray.alpha_cutoff = cutoff;
            }
            rays.write_material(queue, material.word(), &ray);
            let shader = |values: &SurfaceMaterial| values.shader.map(|shader| shader.shader);
            let device = &self.groups.device.clone();
            let reshaded = shader(&old.0) != shader(&values);
            if reshaded {
                material.params = ParamBlock::of_shader(device, shaders, &values);
                material.parameters = super::next_generation();
                if !self.moving_params.contains(&id) {
                    self.moving_params.push(id);
                }
            }
            let rebound = (old.0.micro_detail != values.micro_detail
                || old.0.wetness != values.wetness)
                && material.bound.set_modifiers(
                    device,
                    queue,
                    &mut self.textures,
                    material.detail_image.as_deref(),
                    &values,
                );
            if rebound
                || reshaded
                || old.0.emission_render_texture != values.emission_render_texture
            {
                material.group = self
                    .groups
                    .of(device, &self.textures, render_textures, material);
            }
            self.counts.count(&old.0, old.1, -1);
            self.counts.count(&values, uniform.surface_moves(), 1);
        }
        Ok(())
    }

    pub fn remove(&mut self, rays: &mut SceneRays, id: MaterialId) -> Result<(), SceneError> {
        if !self.get(id)?.users.is_empty() {
            return Err(SceneError::MaterialInUse);
        }
        let material = self.slots.remove(id).unwrap();
        self.counts
            .count(&material.values, material.record_moves(), -1);
        self.counts.count_maps(material.occlusion_specular(), -1);
        if material.bound.modifiers.and_then(|m| m.detail).is_some() {
            self.textures
                .release_detail(material.detail_image.as_deref().unwrap());
        }
        rays.free(material.record);
        for texture in material.textures {
            self.textures.release(rays, texture);
        }
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Materials {
    /// `id`'s shader parameter blocks, this frame's and the previous one,
    /// while it has a shader.
    pub fn parameter_blocks(&self, id: MaterialId) -> Option<[&wgpu::Buffer; 2]> {
        let params = self.slots.get(id)?.params.as_ref()?;
        Some([&params.current, &params.previous])
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod coat_film_tests;
mod counts;
mod edits;
mod group;
pub(crate) mod maps;
mod material;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod normal_layer_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod occlusion_specular_tests;
mod params;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod raster_ray_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sheen_transmission_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tier_tests;
mod validate;
