//! Constant-radiance meshes for explicit GI sampling. Gather once for the
//! whole stack. Anything left out stays on the ordinary probe-hit path.
use crate::InstanceId;
use crate::content::identity::Identity;
use crate::{AlphaMode, RayData, Scene};

use super::buffers::MOST_EMITTERS as CAPACITY;

/// The count, then the same instance, mesh and primitive indices as
/// `scene_decode_hit`. The shader reads the current vertices, pose and
/// material directly from the scene and applies the frame's visibility mask.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Emitters {
    meshes: [Option<(InstanceId, usize)>; CAPACITY],
    // A radiance edit on an existing panel also changes distant receivers.
    emission: [[f32; 3]; CAPACITY],
    pub info: [u32; 4],
    pub triangles: [[u32; 4]; CAPACITY],
}

impl Emitters {
    pub fn bounds(&self, scene: &Scene) -> impl Iterator<Item = [glam::Vec3; 2]> {
        self.meshes[..self.info[0] as usize]
            .iter()
            .flatten()
            .map(|&(id, index)| {
                let instance = scene.instances.get(id).expect("registered light");
                let model = scene.drawn_model(instance.state.model);
                let bounds = if instance.displaced().is_some() {
                    instance.ray_bounds(model)
                } else {
                    instance.mesh_bounds(model, index).unwrap_or(model.bounds)
                };
                crate::scene::static_edits::posed_bounds(bounds, instance.state.pose)
            })
    }
}

#[derive(Default)]
pub(super) struct Cache {
    last: Option<((u64, u64, u64, u32), Emitters)>,
}
impl Cache {
    pub fn sources(&mut self, scene: &Scene, mask: u32) -> Emitters {
        let key = (
            scene.id,
            scene.edits,
            scene.instances.emitter_revision,
            mask,
        );
        if let Some((old, sources)) = &self.last
            && *old == key
        {
            return *sources;
        }
        let sources = gather(scene, mask);
        self.last = Some((key, sources));
        sources
    }
}

fn gather(scene: &Scene, mask: u32) -> Emitters {
    let mut emitters = Emitters::default();
    if scene.ray_data() == RayData::Disabled {
        return emitters;
    }

    // A triangle or quad fixture fits twice in even the smallest
    // four-ray area batch. Keep complex emitters on ordinary rays.
    for (id, instance) in scene.instances.slots.iter() {
        if !instance.state.capture_visible || instance.deformation.is_some() || instance.fades() {
            continue;
        }
        let model = scene.drawn_model(instance.state.model);
        for (index, (mesh, words)) in model.meshes.iter().zip(&model.ray_meshes).enumerate() {
            let count = words.index_count / 3;
            if !(1..=2).contains(&count) || emitters.info[0] + count > CAPACITY as u32 {
                continue;
            }
            let material = scene.drawn_material(mesh.material);
            let m = &material.values;
            let over = instance.material_override.unwrap_or_default();
            if !material.enabled(Some(mask))
                || !m.emits_into_gi
                || !over.emits_into_gi
                || m.unlit
                || (m.emission == [0.; 3] && over.emissive == [0.; 3])
                || m.alpha != AlphaMode::Opaque
                || m.transmissive()
                || m.shader.is_some()
                || m.emission_render_texture.is_some()
                || material.has_emission_map()
                || scene.ray_emission.uses(mesh.material)
            {
                continue;
            }
            emitters.meshes[emitters.info[0] as usize] = Some((id, index));
            emitters.emission[emitters.info[0] as usize] =
                std::array::from_fn(|c| m.emission[c] + over.emissive[c]);
            for primitive in 0..count {
                emitters.triangles[emitters.info[0] as usize] =
                    [id.index() as u32, index as u32, primitive, 0];
                emitters.info[0] += 1;
            }
            if emitters.info[0] == CAPACITY as u32 {
                return emitters;
            }
        }
    }
    emitters
}
