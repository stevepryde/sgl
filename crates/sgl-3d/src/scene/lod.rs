//! Registration of a mesh's alternatives (`lod::MeshLod`); the camera's
//! choice among them is `view::lod`.
use super::candidates::mesh_need;
use super::{Scene, SceneError};
use crate::content::identity::ModelId;
use crate::lod::MeshLod;
use crate::shading::culling::MAX_MESH_LODS;

impl Scene {
    /// Register at most `lod::MAX_MESH_LODS` alternatives, ordered from
    /// detailed to coarse. Selection chooses the last admissible entry,
    /// conservatively bounded to half a primary pixel.
    /// Empty lists restore full detail. No geometry is generated or modified.
    /// Alternatives use the base mesh's transform and material binding.
    /// Their vertices must share its space.
    /// Primary beauty, depth and reflection source raster use the same selection.
    /// While effective world-space reflections run or ray-traced shadows are
    /// in effect, primary raster retains full detail too, so receivers are the
    /// exact ray triangles. With neither, primary raster selects alternatives.
    /// Probes, shadows and scene rays retain full-detail geometry, independently
    /// of the primary camera. Alternatives are meshes of other models,
    /// since a model draws all its meshes; a model named here cannot be
    /// replaced or removed while it is, and replacing `model` clears its
    /// alternatives.
    pub fn set_mesh_lods(
        &mut self,
        model: ModelId,
        mesh: usize,
        alternatives: Vec<MeshLod>,
    ) -> Result<(), SceneError> {
        let owner = self.models.get(model)?;
        let base = owner.meshes.get(mesh).ok_or(SceneError::MissingMesh)?;
        // A deforming instance's vertices are its model's, deformed.
        if owner.deformation.is_some() {
            return Err(SceneError::DeformingModel);
        }
        if alternatives.len() > MAX_MESH_LODS {
            return Err(SceneError::TooManyLods);
        }
        let material = base.material;
        let previous_untangented = base
            .lods
            .iter()
            .filter(|lod| !self.models.lod_tangents(lod))
            .count() as u32;
        // Preserve an existing tangent-capable material boundary even while
        // isotropic: a later material edit may activate anisotropy, and its
        // normal maps take its meshes' vertex frames.
        let requires_tangents = self.materials.get(material)?.untangented == previous_untangented;
        for lod in &alternatives {
            if !lod.max_error.is_finite() || lod.max_error < 0. {
                return Err(SceneError::InvalidLod);
            }
            if lod.model == model {
                return Err(SceneError::LodInSameModel);
            }
            if self.models.get(lod.model)?.deformation.is_some() {
                return Err(SceneError::DeformingModel);
            }
            let alternative = self
                .models
                .get(lod.model)?
                .meshes
                .get(lod.mesh)
                .ok_or(SceneError::MissingMesh)?;
            if self.materials.get(material)?.values.outline.is_some()
                && alternative.count >= 3
                && alternative.outline.is_none()
            {
                return Err(SceneError::MissingOutlineGeometry);
            }
            if requires_tangents && !alternative.tangents {
                return Err(SceneError::MissingAnisotropyTangents);
            }
        }
        // Its instances' candidates of the mesh then count the most
        // sections among its new levels; nothing changes unless they fit.
        let mut meshes = self.candidate_meshes(model, self.models.get(model)?);
        let base = self.models.get(model)?.meshes[mesh].ranges.section_count();
        meshes[mesh].need = mesh_need(base, &alternatives, &self.models);
        if (!alternatives.is_empty() && !self.candidates.chain_fits(model, mesh))
            || !self.candidates_fit(&[(model, &meshes, None)])
        {
            return Err(SceneError::DeviceLimit);
        }
        for (_, p) in self
            .scatter
            .iter()
            .filter(|(_, p)| p.model == model && owner.meshes[mesh].scatter_drawable())
        {
            p.check_radius(self.scatter_level_radius(
                &owner.meshes[mesh],
                self.drawn_material(material).values,
                &alternatives,
            ))?;
            p.check_levels(
                &self.materials.device().limits(),
                owner,
                Some((mesh, alternatives.len())),
            )?;
        }
        self.scatter_model_edit(model);
        self.edited();
        self.outlines.invalidate();
        let previous = std::mem::take(&mut self.models.get_mut(model)?.meshes[mesh].lods);
        self.models
            .clear_lods(&mut self.materials, material, &previous);
        for lod in &alternatives {
            let untangented = !self.models.lod_tangents(lod);
            self.models.get_mut(lod.model)?.lod_uses += 1;
            self.materials.get_mut(material)?.untangented += u32::from(untangented);
            self.materials.reframe(material);
        }
        self.models.get_mut(model)?.meshes[mesh].lods = alternatives;
        // Its instances' candidates of the mesh name its chain and count
        // its levels' sections.
        self.candidates.set_lods(model, mesh, &self.models);
        self.place_candidates_of(&[model]);
        self.scatter_model_edit(model);
        Ok(())
    }
}
