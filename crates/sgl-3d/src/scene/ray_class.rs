//! Material use lists keep each model's ray coverage and BLAS geometry
//! order current, including edits that leave the overall class unchanged.
use super::materials::Materials;
use super::models::{Model, Models};
use super::rays::SceneRays;
use crate::content::identity::ModelId;
use crate::content::material::{AlphaMode, SurfaceMaterial};
use crate::shading::RayQueryForm;

impl super::instances::Instance {
    pub(crate) fn ray_visible(&self, material: &SurfaceMaterial) -> bool {
        !self.draws_blended(material) || material.blend_ray_mask().is_some()
    }

    pub(super) fn portable_ray_candidate(&self) -> bool {
        self.state.capture_visible && self.deformation.is_none() && !self.ray_inactive()
    }
}

impl super::Scene {
    /// A placement reachable by portable rays or admitted to this frame's TLAS.
    pub(super) fn ray_reachable(
        &self,
        id: crate::InstanceId,
        model: &Model,
        instance: &super::instances::Instance,
    ) -> bool {
        use crate::content::identity::Identity;
        (instance.portable_ray_candidate() && model.ray.bvh_root != 0)
            || self
                .acceleration
                .as_ref()
                .is_some_and(|t| t.holds(id.index()))
    }

    pub(crate) fn animated_gi_records(&self) -> bool {
        self.materials.counts.holds_moving_records()
            && self.materials.slots.iter().any(|(material, m)| {
                m.record_moves()
                    && m.enabled(Some(self.rays.visibility_mask))
                    && m.users.keys().any(|&model| {
                        let meshes = self.drawn_model(model);
                        meshes.meshes.iter().any(|mesh| {
                            mesh.material == material && mesh.ray_class != RayClass::None
                        }) && self.instances.of_model(model).iter().any(|&id| {
                            let i = self.instances.get(id).unwrap();
                            i.gi_visible()
                                && i.ray_visible(&m.values)
                                && self.ray_reachable(id, meshes, i)
                        })
                    })
            })
    }
}

/// What rays see of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RayClass {
    /// No triangles with opaque or masked ray coverage.
    None,
    /// A masked mesh, whose cut-out texels a committed hit cannot judge
    /// cheaply: under the baseline form its instances that do not deform are
    /// predicate instances, which the portable walk covers, and it has no
    /// BLAS; under the candidate form it has one, whose masked meshes'
    /// geometries are not opaque, so the query's candidate loop judges them.
    Masked,
    /// Every mesh that stops rays is opaque.
    Opaque,
}

impl RayClass {
    /// Whether a model of this class that does not deform has a BLAS, and
    /// its instances join the TLAS, under `form`.
    pub fn traced(self, form: RayQueryForm) -> bool {
        match self {
            Self::None => false,
            Self::Masked => form == RayQueryForm::Candidates,
            Self::Opaque => true,
        }
    }
}

impl Model {
    /// Keep original indices even when the first eligible mesh follows a gap.
    /// Only the hardware path needs the list. Both paths need the model class.
    pub(super) fn classify(
        &mut self,
        materials: &Materials,
        rays: &SceneRays,
        queue: &wgpu::Queue,
    ) {
        self.ray_class = RayClass::None;
        self.ray_directional_caster = false;
        self.blas_meshes.clear();
        let hardware = rays
            .source()
            .usage()
            .contains(wgpu::BufferUsages::BLAS_INPUT);
        let mut changed = false;
        for (index, mesh) in self.meshes.iter_mut().enumerate() {
            let material = materials
                .get(mesh.material)
                .expect("a mesh's material lives");
            let values = &material.values;
            let class = if mesh.count < 3 || (values.blended() && values.blend_ray_mask().is_none())
            {
                RayClass::None
            } else if values.blend_ray_mask().is_some()
                || matches!(values.alpha, AlphaMode::Mask { .. })
            {
                RayClass::Masked
            } else {
                RayClass::Opaque
            };
            changed |= mesh.ray_class != class;
            mesh.ray_class = class;
            if class != RayClass::None {
                // Fades, cut-outs and disabled groups can only remove hits.
                self.ray_directional_caster |= material.casts_directional_shadows();
                if self.ray_class != RayClass::Masked {
                    self.ray_class = class;
                }
                if hardware {
                    self.blas_meshes.push(index as u32);
                }
            }
        }
        if changed {
            self.blas_revision = super::next_generation();
            if self.geometry_map() != 0 {
                rays.write(queue, self.ray.geometry_table, &self.blas_meshes);
            }
        }
    }

    /// A sorted prefix of mesh indices is already in hardware order.
    pub fn geometry_map(&self) -> u32 {
        match self.blas_meshes.last() {
            Some(&last) if last as usize + 1 != self.blas_meshes.len() => self.ray.geometry_table,
            _ => 0,
        }
    }
}

impl Models {
    pub fn classify_users(
        &mut self,
        users: &[ModelId],
        materials: &Materials,
        rays: &SceneRays,
        queue: &wgpu::Queue,
    ) {
        for &id in users {
            self.slots
                .get_mut(id)
                .expect("a material's user lives")
                .classify(materials, rays, queue);
        }
    }
}
