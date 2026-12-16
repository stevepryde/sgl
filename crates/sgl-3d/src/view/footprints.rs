//! The view's instance footprints (the register's M-23): one draw per mesh
//! of each live changed instance the scene holds (`scene::footprints`) that
//! the view's clip volume meets, in the visibility groups its mask enables,
//! built in prepare into the frame's draw instances; the transparent stage's
//! temporal composition pass draws them from their object records
//! (`stages::transparent::footprints`).
use super::ViewData;
use super::culling::clip_intersects;
use super::draw_list::DrawInstances;
use crate::Scene;
use crate::content::identity::Identity;
use crate::scene::footprints::{MAX_FOOTPRINT_DRAWS, MAX_FOOTPRINT_TRIANGLES, Need};
use crate::shading::uniforms::VIEW_TAA;
use crate::shading::vertex::DrawInstance;

/// One draw: its draw instance in the frame's draw instances, and its
/// vertices, three per triangle per projected pose.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FootprintDraw {
    pub instance: u32,
    pub vertices: u32,
}

/// Integral render-pixel rectangle with a constant reverse depth.
pub(crate) struct Vacated {
    pub pixels: [(u32, u32); 2],
    pub nearest: f32,
}

#[derive(Default)]
pub(crate) struct FootprintList {
    /// Where changed live instances stand.
    pub stands: Vec<FootprintDraw>,
    /// Both poses of moving layers without their own velocity.
    pub moving_alpha: Vec<FootprintDraw>,
    pub vacated: Vec<Vacated>,
    /// The draws' instances, kept for their capacity.
    entries: Vec<DrawInstance>,
}

impl FootprintList {
    /// Whether the view draws no footprint.
    pub fn is_empty(&self) -> bool {
        self.stands.is_empty() && self.vacated.is_empty() && self.moving_alpha.is_empty()
    }

    /// Draws nothing.
    pub fn clear(&mut self) {
        self.stands.clear();
        self.moving_alpha.clear();
        self.vacated.clear();
    }

    /// Replaces the list with the footprints of `scene` that `view`'s clip
    /// volume meets, each mesh whose material's group `mask` enables, and
    /// appends their draw instances to `drawn`. A stand's meshes are its
    /// model's that need one as its materials are now: neither blended,
    /// transmissive nor displaced by a shader (`Scene::footprint_stands`).
    pub fn build(&mut self, drawn: &mut DrawInstances, scene: &Scene, view: &ViewData, mask: u32) {
        self.clear();
        let footprints = &scene.footprints;
        let taa = view.uniform.flags & VIEW_TAA != 0;
        if !taa && footprints.is_empty() {
            return;
        }
        let full_view = || Vacated {
            pixels: view.uniform.viewport.map(|d| (0, d as u32)),
            nearest: 1.,
        };
        if footprints.overflowed(taa) {
            self.vacated.push(full_view());
            return;
        }
        let stable = glam::Mat4::from_cols_array_2d(&view.uniform.stable_view_projection);
        // A model replacement can remove the last blended candidate.
        // Its old bounds still belong to this view.
        let alpha = taa.then(|| {
            footprints
                .alpha
                .marks
                .iter()
                .copied()
                .chain(scene.instances.edited_alpha())
        });
        for mark in footprints
            .departures
            .marks
            .iter()
            .copied()
            .chain(alpha.into_iter().flatten())
        {
            if crate::scene::materials::group_enabled(mark.group, Some(mask))
                && let Some((rect, nearest)) = super::reflected_camera::projected_bounds(
                    stable,
                    std::iter::once((mark.pose, mark.bounds)),
                )
                && nearest >= 0.
            {
                if self.vacated.len() == MAX_FOOTPRINT_DRAWS {
                    self.vacated.clear();
                    self.vacated.push(full_view());
                    return;
                }
                self.vacated.push(Vacated {
                    pixels: super::reflected_camera::padded(
                        rect,
                        view.uniform.viewport.map(|d| d as u32),
                        [0; 2],
                    ),
                    nearest: nearest.min(1.),
                });
            }
        }
        self.entries.clear();
        let clip_from_world = view.view_projection();
        for (stand, _) in &footprints.stands {
            let Some(instance) = scene.instances.slots.get(stand.id) else {
                continue;
            };
            let model = scene.drawn_model(instance.state.model);
            let pose = instance.state.pose;
            if !instance.state.visible
                || !clip_intersects(instance.bounds(model), clip_from_world * pose)
            {
                continue;
            }
            for (index, mesh) in model.meshes.iter().enumerate() {
                let material = scene.drawn_material(mesh.material);
                if mesh.count > 0
                    && scene.need(material, instance.fades()) == Need::Footprint
                    && material.enabled(Some(mask))
                {
                    self.entries.push(DrawInstance {
                        object: stand.id.index() as u32,
                        mesh: model.ray.mesh_word(index),
                        first_index: 0,
                        triangles: mesh.count / 3,
                        first_vertex: 0,
                    });
                }
            }
        }
        let stands = self.entries.len();
        if taa && scene.candidates.blended().next().is_some() {
            let mut triangles: u64 = self.entries.iter().map(|e| u64::from(e.triangles)).sum();
            for (id, instance) in scene.instances.moving_surfaces() {
                let model = scene.drawn_model(instance.state.model);
                let before = stable * instance.previous_pose();
                let after = stable * instance.state.pose;
                for (index, prior) in instance.previous_alpha() {
                    let mesh = &model.meshes[index];
                    let material = scene.drawn_material(mesh.material);
                    if !material.values.plain_alpha()
                        || !material.enabled(Some(mask))
                        || !(clip_intersects(prior, before)
                            || instance
                                .mesh_bounds(model, index)
                                .is_some_and(|b| clip_intersects(b, after)))
                    {
                        continue;
                    }
                    triangles += 2 * u64::from(mesh.count / 3);
                    if self.entries.len() == MAX_FOOTPRINT_DRAWS
                        || triangles > MAX_FOOTPRINT_TRIANGLES
                    {
                        self.vacated.clear();
                        self.vacated.push(full_view());
                        return;
                    }
                    self.entries.push(DrawInstance {
                        object: id.index() as u32,
                        mesh: model.ray.mesh_word(index),
                        first_index: 0,
                        triangles: mesh.count / 3,
                        first_vertex: 0,
                    });
                }
            }
        }
        if self.entries.is_empty() {
            return;
        }
        let first = drawn.append(&self.entries);
        for (index, entry) in self.entries.iter().enumerate() {
            let kind = if index < stands {
                &mut self.stands
            } else {
                &mut self.moving_alpha
            };
            kind.push(FootprintDraw {
                instance: first + index as u32,
                vertices: entry.triangles * if index < stands { 3 } else { 6 },
            });
        }
    }
}
