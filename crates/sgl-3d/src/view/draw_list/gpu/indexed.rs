//! Zero-copy cluster-culled hardware-indexed directional shadow cascade list:
//! for scenes with bounded capture-visible instances (e.g. large static worlds
//! like Bistro plus moving characters), culls static meshes against the
//! cascade's 5 frustum planes using their precomputed 16 m spatial clusters
//! (`scene::shadow_clusters::MeshClusters`), coalesces adjacent cluster index
//! ranges, and draws directly from `scene.geometry`'s existing 12-byte
//! `CasterVertex` positions and `u32` index slabs via `GeometryPass::CaptureShadow`.
//!
//! This gives 100% hardware post-transform vertex cache reuse, zero dummy
//! vertices, zero per-frame index compaction bandwidth, zero extra VRAM, and
//! minimal state switches (all plain opaque casters share one group 2 binding
//! and bind pipelines only per cull mode), while scenes with many instances
//! (> `MAX_INDEXED_INSTANCES`) stay on the GPU-culled path.
use super::super::Binder;
use crate::content::identity::{Identity, MaterialId};
use crate::scene::static_edits::{posed_bounds, posed_grown};
use crate::shading::culling::{CULL_FRUSTUM, CullView};
use crate::shading::vertex::{CASTER_SLOT, DRAW_INSTANCE_SLOT, DrawInstance};
use crate::view::pipelines::{Alpha, GeometryPass, GeometryPipelines, Variant};
use crate::view::population::camera_variant;
use crate::{Mobility, Scene};
use glam::{Vec3, Vec4};
use std::ops::Range;

/// Maximum capture-visible instances handled by the zero-copy cluster-indexed
/// cascade path; scenes beyond this stay on the GPU-culled indirect path.
const MAX_INDEXED_INSTANCES: usize = 64;
/// Maximum static cluster groups walked per cascade before falling back to the
/// GPU-culled indirect path.
const MAX_INDEXED_GROUPS: usize = 8192;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Positions {
    Slab(u32),
    Deformed(u32),
}

struct IndexedCall {
    sort_key: (u8, bool, u8, Positions, u32, u32),
    variant: Variant,
    material: MaterialId,
    plain_opaque: bool,
    positions: Positions,
    index_slab: u32,
    indices: Range<u32>,
    base_vertex: i32,
    instance_slot: u32,
}

/// Zero-copy cluster-culled hardware-indexed draw list for one directional
/// shadow cascade, reusing all CPU and GPU storage across frames (AR-14).
pub(crate) struct IndexedCascade {
    active: bool,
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
            active: false,
            calls: Vec::new(),
            instances: Vec::new(),
            uploaded: Vec::new(),
            buffer,
        }
    }

    pub fn active(&self) -> bool {
        self.active
    }

    pub fn deactivate(&mut self) {
        self.active = false;
        self.calls.clear();
        self.instances.clear();
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn draws(&self) -> usize {
        self.calls.len()
    }

    /// Builds the cascade's zero-copy hardware-indexed calls from `scene` and
    /// `view`'s 5 frustum planes (`left, right, bottom, top, far`). Returns
    /// whether this path is active; when false, the caller draws from the
    /// GPU-culled indirect list.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        view: &CullView,
    ) -> bool {
        self.calls.clear();
        self.instances.clear();
        self.active = false;

        // O(bounded) check: bail out immediately if the scene has too many
        // capture-visible instances or static cluster groups.
        let mut instance_count = 0usize;
        let mut group_count = 0usize;
        for (_, instance) in scene.instances.slots.iter() {
            if !instance.state.capture_visible {
                continue;
            }
            instance_count += 1;
            if instance_count > MAX_INDEXED_INSTANCES {
                return false;
            }
            if instance.mobility == Mobility::Static && instance.deformation.is_none() {
                for posed in &instance.casters {
                    group_count += posed.groups.len();
                    if group_count > MAX_INDEXED_GROUPS {
                        return false;
                    }
                }
            }
        }

        let frustum_cull = view.flags & CULL_FRUSTUM != 0;
        let planes: [Vec4; 5] = std::array::from_fn(|i| Vec4::from_array(view.planes[i]));
        let errors: [Vec4; 5] = std::array::from_fn(|i| Vec4::from_array(view.plane_errors[i]));

        for (id, instance) in scene.instances.slots.iter() {
            if !instance.state.capture_visible {
                continue;
            }
            let pose = instance.state.pose;
            let mirrored = pose.determinant() < 0.;
            let deformed = instance.deformation.is_some();
            let model = scene.drawn_model(instance.state.model);
            let object = id.index() as u32;

            for (mesh_index, mesh) in model.meshes.iter().enumerate() {
                if mesh.count == 0 {
                    continue;
                }
                let material_id = mesh.material;
                let material = scene.drawn_material(material_id);
                if instance.draws_blended(&material.values)
                    || !material.casts_directional_shadow(view.visibility_mask)
                {
                    continue;
                }
                let variant = camera_variant(material, mirrored, deformed);
                let shaded = material.values.shader.is_some();
                let plain_opaque = variant.alpha == Alpha::Opaque && !shaded;
                let grow = material.displacement_bound();
                let alpha_rank = variant.alpha as u8;
                let cull_rank = variant.cull as u8;
                let mat_key = if plain_opaque {
                    0
                } else {
                    material_id.index() as u32
                };

                let (positions, index_slab, index_first, base_vertex, first_vertex) =
                    if let Some(deformation) = &instance.deformation {
                        let model_deform = model
                            .deformation
                            .as_ref()
                            .expect("a deforming instance's model deforms");
                        let word = deformation.positions(model_deform, mesh_index);
                        if frustum_cull {
                            let bounds = posed_grown(
                                posed_bounds(deformation.mesh_bounds[mesh_index], pose),
                                pose,
                                grow,
                            );
                            if !world_reaches(bounds, &planes, &errors) {
                                continue;
                            }
                        }
                        (
                            Positions::Deformed(word),
                            mesh.indices.slab,
                            mesh.indices.first,
                            0i32,
                            0u32,
                        )
                    } else if instance.mobility == Mobility::Static
                        && frustum_cull
                        && let Some(clustered) = &mesh.clusters
                    {
                        let posed = &instance.casters[mesh_index];
                        let first_call = self.calls.len();
                        let instance_slot = self.instances.len() as u32;
                        let pos = Positions::Slab(mesh.positions.slab);
                        let base_v = i32::try_from(mesh.positions.first)
                            .expect("a slab's vertices fit a base vertex");
                        let idx_slab = clustered.indices.slab;
                        let idx_first = clustered.indices.first;
                        let sort_key = (alpha_rank, shaded, cull_rank, pos, idx_slab, mat_key);

                        for (group_index, group_bounds) in posed.groups.iter().enumerate() {
                            if !world_reaches(
                                posed_grown(*group_bounds, pose, grow),
                                &planes,
                                &errors,
                            ) {
                                continue;
                            }
                            let range = clustered.groups[group_index].clone();
                            for (cluster, &cluster_bounds) in clustered.clusters[range.clone()]
                                .iter()
                                .zip(&posed.clusters[range])
                            {
                                if !world_reaches(
                                    posed_grown(cluster_bounds, pose, grow),
                                    &planes,
                                    &errors,
                                ) {
                                    continue;
                                }
                                let start = idx_first + cluster.indices.start;
                                let end = idx_first + cluster.indices.end;
                                // Coalesce adjacent visible clusters into one indexed draw.
                                if let Some(last) = self.calls[first_call..].last_mut()
                                    && last.indices.end == start
                                {
                                    last.indices.end = end;
                                } else {
                                    self.calls.push(IndexedCall {
                                        sort_key,
                                        variant,
                                        material: material_id,
                                        plain_opaque,
                                        positions: pos,
                                        index_slab: idx_slab,
                                        indices: start..end,
                                        base_vertex: base_v,
                                        instance_slot,
                                    });
                                }
                            }
                        }
                        if self.calls.len() > first_call {
                            self.instances.push(DrawInstance {
                                object,
                                mesh: model.ray.mesh_word(mesh_index),
                                first_index: 0,
                                triangles: mesh.count / 3,
                                first_vertex: mesh.positions.first,
                            });
                        }
                        continue;
                    } else {
                        if frustum_cull && let Some(local) = mesh.ranges.bounds() {
                            let bounds = posed_grown(posed_bounds(local, pose), pose, grow);
                            if !world_reaches(bounds, &planes, &errors) {
                                continue;
                            }
                        }
                        let base_v = i32::try_from(mesh.positions.first)
                            .expect("a slab's vertices fit a base vertex");
                        (
                            Positions::Slab(mesh.positions.slab),
                            mesh.indices.slab,
                            mesh.indices.first,
                            base_v,
                            mesh.positions.first,
                        )
                    };

                let instance_slot = self.instances.len() as u32;
                self.instances.push(DrawInstance {
                    object,
                    mesh: model.ray.mesh_word(mesh_index),
                    first_index: 0,
                    triangles: mesh.count / 3,
                    first_vertex,
                });
                self.calls.push(IndexedCall {
                    sort_key: (
                        alpha_rank, shaded, cull_rank, positions, index_slab, mat_key,
                    ),
                    variant,
                    material: material_id,
                    plain_opaque,
                    positions,
                    index_slab,
                    indices: index_first..index_first + mesh.count,
                    base_vertex,
                    instance_slot,
                });
            }
        }

        // Unstable sort uses zero heap allocations (AR-14) and minimizes
        // pipeline, vertex-buffer, index-buffer, and material switches.
        self.calls.sort_unstable_by_key(|c| c.sort_key);

        if !self.instances.is_empty() {
            let needed = (self.instances.len() * std::mem::size_of::<DrawInstance>()) as u64;
            let reallocated = if self.buffer.size() < needed {
                let next = needed.next_power_of_two();
                self.buffer = crate::counters::buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some("cascade indexed instances"),
                        size: next,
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

        self.active = true;
        true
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
        for call in &self.calls {
            if !filter(call.material) {
                continue;
            }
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
                let slice = match call.positions {
                    Positions::Slab(slab) => scene.geometry.buffer(slab).slice(..),
                    Positions::Deformed(word) => scene.rays.source().slice(u64::from(word) * 4..),
                };
                pass.set_vertex_buffer(CASTER_SLOT, slice);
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
                pass.draw_indexed(
                    call.indices.clone(),
                    call.base_vertex,
                    call.instance_slot..call.instance_slot + 1,
                );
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
