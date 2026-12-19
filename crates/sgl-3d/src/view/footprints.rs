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
use crate::scene::footprints::Need;
use crate::shading::vertex::DrawInstance;

/// One draw: its draw instance in the frame's draw instances, and its
/// vertices, three for each of the mesh's triangles.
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
    pub vacated: Vec<Vacated>,
    /// The draws' instances, kept for their capacity.
    entries: Vec<DrawInstance>,
}

impl FootprintList {
    /// Whether the view draws no footprint.
    pub fn is_empty(&self) -> bool {
        self.stands.is_empty() && self.vacated.is_empty()
    }

    /// Draws nothing.
    pub fn clear(&mut self) {
        self.stands.clear();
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
        if footprints.is_empty() {
            return;
        }
        if footprints.overflowed() {
            self.vacated.push(Vacated {
                pixels: view.uniform.viewport.map(|d| (0, d as u32)),
                nearest: 1.,
            });
            return;
        }
        let stable = glam::Mat4::from_cols_array_2d(&view.uniform.stable_view_projection);
        for mark in footprints.bounds() {
            if crate::scene::materials::group_enabled(mark.group, Some(mask))
                && let Some((rect, nearest)) = super::reflected_camera::projected_with_margin(
                    stable,
                    std::iter::once((mark.pose, mark.bounds)),
                    glam::Vec2::splat(mark.reach)
                        / glam::Vec2::from(view.uniform.output_size).max(glam::Vec2::ONE)
                        * 2.,
                )
                && nearest >= 0.
            {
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
        if self.entries.is_empty() {
            return;
        }
        let first = drawn.append(&self.entries);
        for (index, entry) in self.entries.iter().enumerate() {
            self.stands.push(FootprintDraw {
                instance: first + index as u32,
                vertices: entry.triangles * 3,
            });
        }
    }
}
