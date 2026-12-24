use super::voxel::buffers::{DirtyBrick, SectionRef};
use crate::{
    FrameInput, Scene, content::identity::Identity, settings::RenderPreset, shading::dynamic_gi::*,
};
use glam::{DVec3, I64Vec3, UVec3, Vec3};

#[derive(Clone, Copy)]
pub(super) struct Inputs {
    lighting: Lighting,
    pub reuse: bool,
    pub scene: u64,
    pub tier: RenderPreset,
    pub eye: DVec3,
    pub placement: Placement,
    pub(super) revision: u64,
    mask: u32,
    pub output: usize,
}
// Compare the actual frame inputs. Scene edits use a revision so a
// light or decal changed in place invalidates even an unmoved lattice.
#[derive(Clone, Copy, PartialEq)]
struct Lighting {
    local_lights: bool,
    revision: u64,
    layer: Option<crate::scene::sky_layers::Key>,
    directional: [Option<crate::DirectionalLight>; 2],
    sky: crate::FrameEnvironment,
    ambient: crate::HemisphereLight,
    diffuse: crate::EnvironmentLight,
}
impl Inputs {
    pub fn unchanged(&self, old: Self) -> bool {
        self.mask == old.mask
            && self.lighting == old.lighting
            && self.placement.uniform == old.placement.uniform
    }

    pub fn new(scene: &Scene, input: &FrameInput, tier: RenderPreset, local_lights: bool) -> Self {
        let eye = scene.origin() + input.camera.eye.as_dvec3();
        Self {
            lighting: Lighting {
                local_lights,
                revision: scene.gi_lighting,
                layer: scene.applied_sky_layer(input).map(|(key, _)| key),
                directional: input.directional_lights,
                sky: input.environment,
                ambient: input.hemisphere_light,
                diffuse: input.diffuse_environment,
            },
            reuse: false,
            scene: scene.id,
            tier,
            eye,
            placement: Grid::new(tier).placement(eye, scene.origin()),
            revision: scene.gi_edits.revision(),
            mask: input.visibility_mask,
            output: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct Planner {
    pub dirty: Vec<DirtyBrick>,
    pub sections: Vec<SectionRef>,
    pub scrolled: u32,
    visibility: Vec<[Vec3; 2]>,
}
impl Planner {
    pub fn sections(&mut self, scene: &Scene, g: &VoxelGiUniform) {
        self.sections.clear();
        for (id, instance) in scene.instances.slots.iter() {
            if !instance.gi_visible() {
                continue;
            }
            let model = scene.drawn_model(instance.state.model);
            // Registered geometry has private vertices but shares the rest
            // section table. Cull by its conservative posed bounds here,
            // then by the actual triangles in the voxel kernel.
            if instance.displaced().is_some() {
                let bounds = crate::scene::static_edits::posed_bounds(
                    instance.ray_bounds(model),
                    instance.state.pose,
                );
                if !self.dirty.iter().any(|brick| {
                    let grid = g.cascades[brick.cascade as usize];
                    let lo = Vec3::from_array(grid.origin)
                        + UVec3::from_array(brick.base).as_vec3() * grid.cell;
                    let hi = lo + Vec3::splat(BRICK as f32 * grid.cell);
                    bounds[0].cmple(hi).all() && bounds[1].cmpge(lo).all()
                }) {
                    continue;
                }
            }
            for (index, mesh) in model.meshes.iter().enumerate() {
                let material = scene.drawn_material(mesh.material);
                let m = &material.values;
                if m.transmissive() || mesh.ray_class == crate::scene::ray_class::RayClass::None {
                    continue;
                }
                self.sections.extend(SectionRef::of(
                    id.index() as u32,
                    model.ray.mesh_word(index),
                    &mesh.ranges,
                    instance.displaced().map_or(0, |p| p.vertices()),
                ));
            }
        }
    }
    pub fn plan(&mut self, scene: &Scene, next: &Inputs, old: Option<Inputs>) {
        self.dirty.clear();
        self.scrolled = 0;
        let g = next.placement.uniform;
        let old = old.filter(|i| i.scene == next.scene && i.tier == next.tier);
        self.visibility.clear();
        if let Some(i) = old.filter(|i| i.mask != next.mask) {
            for (_, instance) in scene.instances.slots.iter() {
                if !instance.gi_visible() {
                    continue;
                }
                let model = scene.drawn_model(instance.state.model);
                for (index, mesh) in model.meshes.iter().enumerate() {
                    let m = scene.drawn_material(mesh.material);
                    if m.enabled(Some(i.mask)) != m.enabled(Some(next.mask))
                        && let Some(bounds) = instance.mesh_bounds(model, index)
                    {
                        self.visibility
                            .push(crate::scene::static_edits::posed_bounds(
                                instance.ray_edit_bounds(bounds),
                                instance.state.pose,
                            ));
                    }
                }
            }
        }
        let edits = old.and_then(|i| scene.gi_edits.since(i.revision));
        for c in 0..g.count as usize {
            let grid = g.cascades[c];
            let delta = old.map(|i| next.placement.cells[c] - i.placement.cells[c]);
            for z in (0..g.n).step_by(BRICK as usize) {
                for y in (0..g.n).step_by(BRICK as usize) {
                    for x in (0..g.n).step_by(BRICK as usize) {
                        let base = UVec3::new(x, y, z);
                        let entering = delta.is_some_and(|d| {
                            let q = base.as_i64vec3() + d;
                            q.cmplt(I64Vec3::ZERO).any()
                                || q.cmpge(I64Vec3::splat(i64::from(g.n))).any()
                        });
                        let lo = Vec3::from_array(grid.origin) + base.as_vec3() * grid.cell;
                        let hi = lo + Vec3::splat(BRICK as f32 * grid.cell);
                        if entering {
                            self.scrolled += 1;
                        }
                        if entering
                            || edits.clone().is_none_or(|changes| {
                                changes
                                    .map(|e| e.bounds)
                                    .chain(self.visibility.iter().copied())
                                    .any(|bounds| {
                                        bounds[0].cmple(hi).all() && bounds[1].cmpge(lo).all()
                                    })
                            })
                        {
                            self.dirty.push(DirtyBrick {
                                base: base.to_array(),
                                cascade: c as u32,
                            });
                        }
                    }
                }
            }
        }
    }
}
