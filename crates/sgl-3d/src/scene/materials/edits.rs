//! The `Scene` operations that add, read, edit and remove materials.
use super::super::candidates::CandidateMesh;
use super::super::{Scene, SceneError};
use crate::asset::{Image, Material as AuthoredMaterial};
use crate::content::identity::{MaterialId, ModelId};
use crate::content::material::SurfaceMaterial;
use crate::shading::material::pack_toon;

impl Scene {
    /// Adds `materials`, whose texture indices index `images`. Materials
    /// share decoded RGBA8 maps of the same size, content and colour/data
    /// uses even across uploads. A texture lives while a
    /// material uses it. A decoded image's mips are filtered here; a
    /// compressed one's are uploaded as stored. Returns their identities in
    /// order.
    pub fn add_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        materials: &[AuthoredMaterial],
        images: &[Image],
    ) -> Result<Vec<MaterialId>, SceneError> {
        let ids = self
            .materials
            .add(device, queue, &mut self.rays, materials, images);
        // A failure after the source grew still leaves it grown.
        self.refresh_scene_group(device);
        ids
    }

    /// A material's current values.
    pub fn material(&self, id: MaterialId) -> Result<SurfaceMaterial, SceneError> {
        Ok(self.materials.get(id)?.values)
    }

    /// Replaces a material's values, its alpha mode among them. Anisotropy
    /// needs authored tangent frames on every mesh drawn with the material.
    /// Textures stay as added; `emission_render_texture` names a render
    /// texture of this scene or none (`SceneError::UnknownRenderTexture`),
    /// and `planar_reflector` a planar reflector of this scene or none
    /// (`UnknownPlanarReflector`), on an opaque or masked material or a lit transmitting Blend receiver
    /// (`BlendedPlanarReflector`).
    /// Outline activation needs prepared geometry at every level. Blended,
    /// transmissive and vertex-displaced surfaces cannot carry ink.
    /// Invalid outline factors, toon shading or a non-finite normal, coat-normal or bump scale
    /// returns `SceneError::InvalidMaterialFactors` without changing the material.
    pub fn set_material(
        &mut self,
        queue: &wgpu::Queue,
        id: MaterialId,
        values: SurfaceMaterial,
    ) -> Result<(), SceneError> {
        let material = self.materials.get(id)?;
        let old = material.values;
        for (_, p) in self
            .scatter
            .iter()
            .filter(|(_, p)| material.users.contains_key(&p.model))
        {
            let mut meshes = self
                .drawn_model(p.model)
                .meshes
                .iter()
                .filter(|m| m.material == id && m.scatter_drawable())
                .peekable();
            if meshes.peek().is_none() {
                continue;
            }
            if !super::super::scatter::eligible(&values) {
                return Err(SceneError::InvalidScatter);
            }
            if old.shader != values.shader {
                for mesh in meshes {
                    p.check_radius(self.scatter_radius(mesh, values))?;
                }
            }
        }
        if values.outline.is_some() && old.outline.is_none() {
            self.materials.validate_edit(
                (
                    &self.shaders,
                    &self.render_textures,
                    &self.planar_reflectors,
                ),
                id,
                &values,
            )?;
            for &model in material.users.keys() {
                for mesh in self
                    .models
                    .get(model)?
                    .meshes
                    .iter()
                    .filter(|m| m.material == id)
                {
                    mesh.require_outline()?;
                    for level in &mesh.lods {
                        self.models.get(level.model)?.meshes[level.mesh].require_outline()?;
                    }
                }
            }
        }
        let modifiers_changed = material.modifier_shading_changed(&values);
        if let Some(m) = self.water_medium.filter(|m| m.surface == id) {
            m.validate_bound(values, m.bound(self))?;
            crate::WaterMedium::validate_surface(values)?;
        }
        // Blended and transmissive meshes have no draw candidates: a
        // material that becomes or stops being either adds or removes its
        // users' instances' ones.
        // Faded instances omit opaque meshes but retain masked ones.
        let blending = old.blended() != values.blended();
        let population_changed = blending
            || (old.alpha == crate::AlphaMode::Opaque)
                != (values.alpha == crate::AlphaMode::Opaque);
        let users: Vec<ModelId> = self.materials.get(id)?.users.keys().copied().collect();
        if population_changed {
            // Each user model's instances, in the order they are placed
            // again below, take the material's meshes as blended or not.
            let meshes: Vec<Vec<CandidateMesh>> = users
                .iter()
                .map(|&model| {
                    let mut meshes = self.candidate_meshes(model, self.drawn_model(model));
                    let owner = &self.drawn_model(model).meshes;
                    for (mesh, shape) in owner.iter().zip(&mut meshes) {
                        if mesh.material == id {
                            shape.blended = values.blended();
                            shape.look.opaque = values.alpha == crate::AlphaMode::Opaque;
                        }
                    }
                    meshes
                })
                .collect();
            let plan: Vec<_> = users
                .iter()
                .zip(&meshes)
                .map(|(&model, meshes)| (model, meshes.as_slice(), None))
                .collect();
            if !self.candidates_fit(&plan) {
                return Err(SceneError::DeviceLimit);
            }
        }
        let geometry_changed = old.draws_other_geometry(&values);
        self.materials.set(
            queue,
            (
                &self.rays,
                &self.shaders,
                &self.render_textures,
                &self.planar_reflectors,
            ),
            id,
            values,
        )?;
        if old != values {
            self.scatter_material_edit(id, old);
        }
        if old.outline != values.outline {
            self.outlines.invalidate();
            self.footprint_ink(id, &users);
        }
        if old.transport_changed(&values) {
            let structural = geometry_changed
                || old.transmissive() != values.transmissive()
                || old.ray_alpha_cutoff != values.ray_alpha_cutoff
                || (values.ray_alpha_cutoff.is_some() && old.base[3] != values.base[3]);
            for &model in &users {
                let owner = self.models.get(model)?;
                for i in self.instances.gi_placements(model) {
                    for (index, mesh) in owner.meshes.iter().enumerate() {
                        if mesh.material == id
                            && let Some(bounds) = i.mesh_bounds(owner, index)
                        {
                            let bounds = crate::scene::static_edits::posed_bounds(
                                i.ray_edit_bounds(bounds),
                                i.state.pose,
                            );
                            if structural {
                                self.gi_edits.record(bounds);
                            } else {
                                self.gi_edits.record_surface(bounds);
                            }
                        }
                    }
                }
            }
        }
        let shader = |values: &SurfaceMaterial| values.shader.map(|shader| shader.shader);
        if shader(&old) != shader(&values) {
            self.materials
                .counts
                .count_shader(&self.shaders, shader(&old), -1);
            self.materials
                .counts
                .count_shader(&self.shaders, shader(&values), 1);
            self.shaders.count(shader(&old), id, -1);
            self.shaders.count(shader(&values), id, 1);
        }
        self.render_textures.count(old.emission_render_texture, -1);
        self.render_textures
            .count(values.emission_render_texture, 1);
        self.planar_reflectors.count(old.planar_reflector, -1);
        self.planar_reflectors.count(values.planar_reflector, 1);
        if blending
            || old.blend_ray_mask().is_some() != values.blend_ray_mask().is_some()
            || std::mem::discriminant(&old.alpha) != std::mem::discriminant(&values.alpha)
        {
            self.models
                .classify_users(&users, &self.materials, &self.rays, queue);
            // What rays stop at changed, and so which static instances the
            // portable BVH covers.
            self.ray_instances.rebuild_statics();
        }
        if population_changed {
            self.place_candidates_of(&users);
        }
        self.candidates
            .material_changed(id, super::super::candidates::look(self.materials.get(id)?));
        if old.toon.map(pack_toon) != values.toon.map(pack_toon)
            || old.base[..3] != values.base[..3]
            || old.emission != values.emission
            || old.unlit != values.unlit
            || modifiers_changed
        {
            self.footprint_colour(id, &users);
        }
        // Where its users' visible instances stand, drawn as it draws now (M-23).
        if geometry_changed {
            for &model in &users {
                self.footprint_model_stands(model);
            }
        }
        Ok(())
    }

    /// Removes a material no model's mesh uses.
    pub fn remove_material(&mut self, id: MaterialId) -> Result<(), SceneError> {
        let values = self.materials.get(id)?.values;
        if self
            .caustics
            .as_ref()
            .is_some_and(|s| s.config.receiver == id)
            || self.water_medium.is_some_and(|m| m.surface == id)
        {
            return Err(SceneError::MaterialInUse);
        }
        self.materials.remove(&mut self.rays, id)?;
        self.detach_ray_emission(id);
        let shader = values.shader.map(|s| s.shader);
        self.materials
            .counts
            .count_shader(&self.shaders, shader, -1);
        self.shaders.count(shader, id, -1);
        self.render_textures
            .count(values.emission_render_texture, -1);
        self.planar_reflectors.count(values.planar_reflector, -1);
        Ok(())
    }
}
