//! The surfaces of a scene whose material names something a frame tests
//! against its views on the CPU: a render texture (a screen) or a planar
//! reflector (a mirror).
use super::Scene;
use crate::content::identity::{Identity, InstanceId, ModelId};
use crate::content::material::SurfaceMaterial;

/// A mesh of a visible instance drawn with a material that names `name`.
pub(crate) struct Named<K> {
    pub name: K,
    /// Its instance's pose.
    pub pose: glam::Mat4,
    /// Its mesh's bounds in its model's space, with those of its levels of
    /// detail, grown by what its material's shader may move a vertex.
    pub bounds: [glam::Vec3; 2],
    /// Its material's visibility group.
    group: u32,
}

impl<K> Named<K> {
    /// Whether a view whose visibility mask is `mask` draws it.
    pub fn enabled(&self, mask: u32) -> bool {
        super::materials::group_enabled(self.group, Some(mask))
    }
}

/// The surfaces gathered for a frame, and the models drawn with a material
/// that names something, kept from frame to frame so that gathering
/// allocates nothing once they have grown (AR-14).
pub(crate) struct Gathered<K> {
    pub surfaces: Vec<Named<K>>,
    models: Vec<ModelId>,
    /// Those models' instances, in index order.
    instances: Vec<InstanceId>,
}

impl<K> Default for Gathered<K> {
    fn default() -> Self {
        Self {
            surfaces: Vec::new(),
            models: Vec::new(),
            instances: Vec::new(),
        }
    }
}

impl<K> Gathered<K> {
    /// Empties its lists, keeping their room.
    pub fn clear(&mut self) {
        self.surfaces.clear();
        self.models.clear();
        self.instances.clear();
    }
}

impl Scene {
    /// The surfaces whose material `names` something, into `gathered`:
    /// none without such a material. The cull draws a mesh, or the level of
    /// detail it chooses in its place, by its own bounds, so a surface's
    /// hold them all. `names` is given a mesh's material and whether its
    /// instance draws it blended (`Instance::draws_blended`), false where it
    /// is asked of a material alone.
    pub(crate) fn named_surfaces<K: Copy>(
        &self,
        names: impl Fn(&SurfaceMaterial, bool) -> Option<K>,
        gathered: &mut Gathered<K>,
    ) {
        gathered.clear();
        let Gathered {
            surfaces,
            models,
            instances,
        } = gathered;
        // The models drawn with a material that names something: few.
        for (_, material) in self.materials.slots.iter() {
            if names(&material.values, false).is_some() {
                for &model in material.users.keys() {
                    if !models.contains(&model) {
                        models.push(model);
                    }
                }
            }
        }
        // Their instances only, in index order, as a walk of every
        // instance meets them.
        for &model in models.iter() {
            instances.extend_from_slice(self.instances.of_model(model));
        }
        instances.sort_unstable_by_key(|id| id.index());
        for &id in instances.iter() {
            let instance = self
                .instances
                .slots
                .get(id)
                .expect("a listed instance lives");
            if !instance.state.visible {
                continue;
            }
            let model = self.drawn_model(instance.state.model);
            for (index, mesh) in model.meshes.iter().enumerate() {
                let material = self.drawn_material(mesh.material);
                let blended = instance.draws_blended(&material.values);
                let Some(name) = names(&material.values, blended) else {
                    continue;
                };
                let levels = mesh
                    .lods
                    .iter()
                    .filter_map(|lod| self.drawn_model(lod.model).meshes[lod.mesh].ranges.bounds());
                let Some(bounds) = instance
                    .mesh_bounds(model, index)
                    .into_iter()
                    .chain(levels)
                    .reduce(|[low, high], [a, b]| [low.min(a), high.max(b)])
                else {
                    continue;
                };
                surfaces.push(Named {
                    name,
                    pose: instance.state.pose,
                    bounds: super::static_edits::grown(bounds, material.displacement_bound()),
                    group: material.values.visibility_group,
                });
            }
        }
    }
}
