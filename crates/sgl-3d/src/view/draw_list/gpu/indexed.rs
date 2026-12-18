//! A directional cascade's CPU-built indexed list (D-163, D-180): the
//! static instances' indexed casters (`Mesh::indexed_caster`), which the
//! cascade's GPU cull leaves to it (`CULL_INDEXED_CASTERS`). Each is culled
//! against the cascade's 5 frustum planes by its precomputed 16 m spatial
//! clusters (`scene::shadow_clusters::MeshClusters`), its 64 m groups
//! first; adjacent visible clusters' index ranges coalesce per instance, and
//! equal ranges across instances merge into one instanced `draw_indexed`
//! straight from `scene.geometry`'s 12-byte `CasterVertex` positions and
//! `u32` cluster index slabs via `GeometryPass::CaptureShadow`.
//!
//! An indexed draw shades a vertex its triangles share once, where the
//! GPU-built list pulls three vertices a triangle of a section that does
//! not pair, with no compaction and no extra memory; plain opaque casters
//! share one group 2 binding and bind pipelines only per cull mode. It
//! walks only the instances the scene indexes as holding an indexed caster
//! (`Candidates::indexed_casters`), and instances of the same mesh and
//! visible cluster range share one instanced draw, so scattered static
//! props issue one draw per mesh and cascade; the cascade's other casters
//! stay on its GPU-built list in the same pass.
use super::super::Binder;
use crate::Scene;
use crate::content::identity::{Identity, MaterialId};
use crate::scene::static_edits::posed_grown;
use crate::shading::culling::{CULL_FRUSTUM, CullView};
use crate::shading::vertex::{CASTER_SLOT, DRAW_INSTANCE_SLOT, DrawInstance};
use crate::view::pipelines::{Alpha, GeometryPass, GeometryPipelines, Variant};
use crate::view::population::camera_variant;
use glam::{Vec3, Vec4};
use std::ops::Range;

type SortKey = (u8, bool, u8, u32, u32, u32, i32, u32, u32);

struct IndexedCall {
    sort_key: SortKey,
    variant: Variant,
    material: MaterialId,
    plain_opaque: bool,
    positions: u32,
    index_slab: u32,
    indices: Range<u32>,
    base_vertex: i32,
    instance: DrawInstance,
}

/// One directional cascade's CPU-built indexed list, reusing all CPU and
/// GPU storage across frames (AR-14).
pub(crate) struct IndexedCascade {
    calls: Vec<IndexedCall>,
    instances: Vec<DrawInstance>,
    uploaded: Vec<DrawInstance>,
    buffer: wgpu::Buffer,
}

impl IndexedCascade {
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("cascade indexed instances"),
                size: 64 * std::mem::size_of::<DrawInstance>() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        Self {
            calls: Vec::new(),
            instances: Vec::new(),
            uploaded: Vec::new(),
            buffer,
        }
    }

    /// Ends its calls, for a view that does not draw them.
    pub fn clear(&mut self) {
        self.calls.clear();
        self.instances.clear();
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn draws(&self) -> usize {
        self.calls.chunk_by(|a, b| a.sort_key == b.sort_key).count()
    }

    /// Builds the cascade's indexed calls from `scene`'s indexed casters and
    /// `view`'s 5 frustum planes (`left, right, bottom, top, far`).
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        view: &CullView,
    ) {
        self.clear();
        let frustum_cull = view.flags & CULL_FRUSTUM != 0;
        let planes: [Vec4; 5] = std::array::from_fn(|i| Vec4::from_array(view.planes[i]));
        let errors: [Vec4; 5] = std::array::from_fn(|i| Vec4::from_array(view.plane_errors[i]));
        let reaches = |bounds| !frustum_cull || world_reaches(bounds, &planes, &errors);

        for index in scene.candidates.indexed_casters() {
            let instance = scene
                .instances
                .slots
                .at(index)
                .expect("an indexed instance lives");
            if !instance.state.capture_visible {
                continue;
            }
            let pose = instance.state.pose;
            let mirrored = crate::shading::uniforms::object_mirrored(pose) != 0;
            let model = scene.drawn_model(instance.state.model);
            for (mesh_index, mesh) in model.meshes.iter().enumerate() {
                let Some(clustered) = mesh.clusters.as_ref().filter(|_| mesh.indexed_caster())
                else {
                    continue;
                };
                let material_id = mesh.material;
                let material = scene.drawn_material(material_id);
                if instance.draws_blended(&material.values)
                    || !material.casts_directional_shadow(view.visibility_mask)
                {
                    continue;
                }
                let variant = camera_variant(material, mirrored, false);
                let shaded = material.values.shader.is_some();
                let plain_opaque = variant.alpha == Alpha::Opaque
                    && !shaded
                    && variant.modifiers == Default::default();
                let grow = material.displacement_bound();
                let posed = &instance.casters[mesh_index];
                let first_call = self.calls.len();
                let positions = mesh.positions.slab;
                let base_vertex = i32::try_from(mesh.positions.first)
                    .expect("a slab's vertices fit a base vertex");
                let index_slab = clustered.indices.slab;
                let first_index = clustered.indices.first;
                let material_key = if plain_opaque {
                    0
                } else {
                    material_id.index() as u32
                };
                let draw_instance = DrawInstance {
                    object: index as u32,
                    mesh: model.ray.mesh_word(mesh_index),
                    first_index: 0,
                    triangles: mesh.count / 3,
                    first_vertex: mesh.positions.first,
                };
                for (group, &group_bounds) in posed.groups.iter().enumerate() {
                    if !reaches(posed_grown(group_bounds, pose, grow)) {
                        continue;
                    }
                    let range = clustered.groups[group].clone();
                    for (cluster, &cluster_bounds) in clustered.clusters[range.clone()]
                        .iter()
                        .zip(&posed.clusters[range])
                    {
                        if !reaches(posed_grown(cluster_bounds, pose, grow)) {
                            continue;
                        }
                        let start = first_index + cluster.indices.start;
                        let end = first_index + cluster.indices.end;
                        // Adjacent visible clusters coalesce into one draw.
                        if let Some(last) = self.calls[first_call..].last_mut()
                            && last.indices.end == start
                        {
                            last.indices.end = end;
                            last.sort_key.8 = end;
                        } else {
                            self.calls.push(IndexedCall {
                                sort_key: (
                                    variant.alpha as u8,
                                    shaded,
                                    variant.cull as u8,
                                    positions,
                                    index_slab,
                                    material_key,
                                    base_vertex,
                                    start,
                                    end,
                                ),
                                variant,
                                material: material_id,
                                plain_opaque,
                                positions,
                                index_slab,
                                indices: start..end,
                                base_vertex,
                                instance: draw_instance,
                            });
                        }
                    }
                }
            }
        }

        // An unstable sort allocates nothing (AR-14), orders pipeline,
        // vertex buffer, index buffer and material switches, and groups
        // instances that draw the same cluster range so `issue` submits them
        // as one instanced `draw_indexed`.
        self.calls.sort_unstable_by_key(|c| c.sort_key);
        self.instances.extend(self.calls.iter().map(|c| c.instance));

        if !self.instances.is_empty() {
            let needed = (self.instances.len() * std::mem::size_of::<DrawInstance>()) as u64;
            let reallocated = if self.buffer.size() < needed {
                self.buffer = crate::counters::buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some("cascade indexed instances"),
                        size: needed.next_power_of_two(),
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                );
                true
            } else {
                false
            };
            if reallocated || self.instances != self.uploaded {
                crate::counters::write_buffer(
                    queue,
                    &self.buffer,
                    0,
                    bytemuck::cast_slice(&self.instances),
                );
                self.uploaded.clear();
                self.uploaded.extend_from_slice(&self.instances);
            }
        }
    }

    pub fn issue(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        filter: &dyn Fn(MaterialId) -> bool,
    ) -> usize {
        if self.calls.is_empty() {
            return 0;
        }
        pass.set_bind_group(1, &scene.scene_group, &[]);
        pass.set_vertex_buffer(DRAW_INSTANCE_SLOT, self.buffer.slice(..));
        let mut binder = Binder::new(pipelines, GeometryPass::CaptureShadow);
        let mut positions = None;
        let mut index_slab = None;
        let mut opaque_material = None;
        let mut issued = 0;
        let mut at = 0;
        while at < self.calls.len() {
            let call = &self.calls[at];
            if !filter(call.material) {
                at += 1;
                continue;
            }
            let start = at as u32;
            at += 1;
            while at < self.calls.len()
                && self.calls[at].sort_key == call.sort_key
                && filter(self.calls[at].material)
            {
                at += 1;
            }
            let end = at as u32;
            // Plain opaque casters ignore group 2; keep one stable material
            // bound so Binder avoids redundant group 2 switches across opaque
            // materials.
            let material = if call.plain_opaque {
                *opaque_material.get_or_insert(call.material)
            } else {
                call.material
            };
            let bound = binder.bind(pass, scene, call.variant, material);
            if positions != Some(call.positions) {
                pass.set_vertex_buffer(
                    CASTER_SLOT,
                    scene.geometry.buffer(call.positions).slice(..),
                );
                positions = Some(call.positions);
            }
            if index_slab != Some(call.index_slab) {
                pass.set_index_buffer(
                    scene.geometry.buffer(call.index_slab).slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                index_slab = Some(call.index_slab);
            }
            if bound {
                pass.draw_indexed(call.indices.clone(), call.base_vertex, start..end);
            }
            issued += 1;
        }
        issued
    }
}

/// Conservative test of world-space AABB `bounds` against the 5 cascade
/// frustum planes (no near plane), matching `culling.wgsl::cull_reaches`.
#[inline]
fn world_reaches(bounds: [Vec3; 2], planes: &[Vec4; 5], errors: &[Vec4; 5]) -> bool {
    let [lo, hi] = bounds;
    if !lo.is_finite() || !hi.is_finite() {
        return true;
    }
    let center = (lo + hi) * 0.5;
    let extent = (hi - lo) * 0.5;
    let largest = lo.abs().max(hi.abs());
    for i in 0..5 {
        let p = planes[i];
        let e = errors[i];
        let tolerance = e.x * largest.x + e.y * largest.y + e.z * largest.z + e.w;
        let max_dist = p.x * center.x
            + p.y * center.y
            + p.z * center.z
            + p.w
            + p.x.abs() * extent.x
            + p.y.abs() * extent.y
            + p.z.abs() * extent.z;
        if max_dist < -tolerance {
            return false;
        }
    }
    true
}
