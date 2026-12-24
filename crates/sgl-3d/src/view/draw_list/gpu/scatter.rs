//! One run per mesh and winding. Each phase and level has room for all
//! placements of that winding. The camera's binding also serves local faces.
use super::*;
use crate::ScatterId;
use crate::shading::culling::{DrawCandidate, MAX_MESH_LODS};
use glam::Vec3;
use wgpu::BufferUsages as U;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Params {
    pub current: [f32; 4],
    pub previous: [f32; 4],
    pub candidate: DrawCandidate,
    pub count: u32,
    pub levels: u32,
    pub radius: f32,
    pub displacement: f32,
}

pub(crate) struct Run {
    pub active: bool,
    pub params: wgpu::Buffer,
    pub placements: wgpu::Buffer,
    pub commands: wgpu::Buffer,
    pub regions: wgpu::Buffer,
    pub groups: [u32; 2],
    reset: wgpu::Buffer,
    raster: Vec<(wgpu::BindGroup, wgpu::BindGroup)>,
    id: ScatterId,
    #[cfg(feature = "diagnostics")]
    pub model: crate::ModelId,
    mesh: usize,
    mirrored: bool,
    pub material: MaterialId,
    pub levels: u32,
    count: u32,
}

impl GpuList {
    /// A reused cascade can skip preparation for many frames. Drop a
    /// removed population even when it never intersected that layer.
    pub fn retain_scatter(&mut self, scene: &Scene) {
        self.scatter.retain_mut(|r| {
            if scene.scatter.get(r.id).is_none() {
                return false;
            }
            scene.retain_scatter_groups(r.material, &mut r.raster);
            true
        });
    }

    pub fn prepare_scatter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        view: CullView,
        eyes: [Vec3; 2],
        late: LatePhase,
    ) {
        // Installed models and their winding ranges are immutable. Keep
        // their runs in scene iteration order, including hidden runs once
        // warmed, so the compute bindings keep the same slots too.
        self.retain_scatter(scene);
        let mut index = 0;
        for (id, p) in scene.scatter.iter() {
            if !self.camera && !p.casts {
                continue;
            }
            let model = scene.drawn_model(p.model);
            for (mesh, m) in model.meshes.iter().enumerate() {
                let Some([lo, hi]) = m.ranges.bounds() else {
                    continue;
                };
                let material = scene.drawn_material(m.material);
                let active = if self.camera {
                    material.enabled(Some(view.visibility_mask))
                } else {
                    material.casts_directional_shadow(view.visibility_mask)
                };
                let levels = if self.camera {
                    1 + m.lods.len() as u32
                } else {
                    1
                };
                let phases = if late == LatePhase::Off { 1 } else { 2 };
                for (mirrored, range) in p.sides() {
                    let count = range.end - range.start;
                    if count == 0 {
                        continue;
                    }
                    let installed = self
                        .scatter
                        .get(index)
                        .is_some_and(|r| (r.id, r.mesh, r.mirrored) == (id, mesh, mirrored));
                    if !active {
                        if installed {
                            self.scatter[index].active = false;
                            index += 1;
                        }
                        continue;
                    }
                    let chunk_range = p.side_chunks(mirrored);
                    let chunks = chunk_range.end - chunk_range.start;
                    let params = Params {
                        current: eyes[0].extend(0.).to_array(),
                        previous: eyes[1].extend(0.).to_array(),
                        candidate: DrawCandidate {
                            bounds_min: lo.to_array(),
                            object: chunk_range.start,
                            bounds_max: hi.to_array(),
                            mesh: model.ray.mesh_word(mesh),
                            draw_set: 0,
                            chain: scene.candidates.chain(p.model, mesh),
                            positions: if m.positions.count == 0 {
                                crate::shading::vertex::NO_POSITIONS
                            } else {
                                m.positions.first
                            },
                            flags: chunks,
                        },
                        count,
                        levels,
                        radius: scene.scatter_radius(m, material.values),
                        displacement: material.displacement_bound(),
                    };
                    let mut reset = [[0u32; 4]; (1 + MAX_MESH_LODS) * 2];
                    for phase in 0..phases {
                        let base = (phase * levels) as usize;
                        reset[base][0] = m.count;
                        for (i, lod) in m.lods.iter().take(levels as usize - 1).enumerate() {
                            reset[base + 1 + i][0] =
                                scene.drawn_model(lod.model).meshes[lod.mesh].count;
                        }
                    }
                    let reset = bytemuck::cast_slice(&reset[..(levels * phases) as usize]);
                    let size = bytes_of::<DrawInstance>(count * levels * phases);
                    if !installed
                        || self.scatter[index].levels != levels
                        || self.scatter[index].regions.size() != size
                    {
                        let buffer = |label, size, usage| {
                            crate::counters::buffer(
                                device,
                                &wgpu::BufferDescriptor {
                                    label: Some(label),
                                    size,
                                    usage,
                                    mapped_at_creation: false,
                                },
                            )
                        };
                        let run = Run {
                            active,
                            id,
                            mesh,
                            mirrored,
                            material: m.material,
                            count,
                            levels,
                            #[cfg(feature = "diagnostics")]
                            model: p.model,
                            groups: dispatch_side(chunks),
                            placements: p.buffer.clone(),
                            raster: Vec::new(),
                            params: buffer(
                                "scatter view",
                                size_of::<Params>() as u64,
                                U::STORAGE | U::COPY_DST,
                            ),
                            reset: buffer(
                                "scatter counts",
                                reset.len() as u64,
                                U::COPY_SRC | U::COPY_DST,
                            ),
                            commands: buffer(
                                "scatter commands",
                                reset.len() as u64 + 4 * u64::from(chunks),
                                U::COPY_DST | U::STORAGE | U::INDIRECT | U::COPY_SRC,
                            ),
                            regions: buffer(
                                "visible placements",
                                size,
                                U::STORAGE | U::VERTEX | U::COPY_SRC,
                            ),
                        };
                        if !installed {
                            self.scatter.insert(index, run)
                        } else {
                            self.scatter[index] = run
                        }
                    }
                    let run = &mut self.scatter[index];
                    run.active = true;
                    crate::counters::write_buffer(
                        queue,
                        &run.params,
                        0,
                        bytemuck::bytes_of(&params),
                    );
                    crate::counters::write_buffer(queue, &run.reset, 0, reset);
                    scene.scatter_group(m.material, &p.buffer, &run.params, &mut run.raster);
                    index += 1;
                }
            }
        }
    }

    pub fn active_scatter(&self) -> impl Iterator<Item = &Run> {
        self.scatter.iter().filter(|r| r.active)
    }

    pub fn draw_local_scatter(
        &self,
        scene: &Scene,
        pipelines: &mut GeometryPipelines,
        pass: &mut wgpu::RenderPass<'_>,
        clip: Mat4,
        light: (Vec3, f32),
    ) -> usize {
        let mut binder = Binder::new(pipelines, GeometryPass::LocalShadow);
        let mut issued = 0;
        for r in self.active_scatter() {
            let p = scene.scatter.get(r.id).unwrap();
            if !p.casts {
                continue;
            }
            let material = scene.drawn_material(r.material);
            let mesh = &scene.drawn_model(p.model).meshes[r.mesh];
            let radius = scene.scatter_radius(mesh, material.values);
            let mut bound = None;
            for chunk in &p.chunks {
                if (chunk.range.start >= p.split) != r.mirrored
                    || !local_reaches(chunk.bounds(radius), clip, light)
                {
                    continue;
                }
                if *bound.get_or_insert_with(|| {
                    pass.set_vertex_buffer(
                        0,
                        scene
                            .geometry
                            .buffer(mesh.positions.slab)
                            .slice(u64::from(mesh.positions.first) * 12..),
                    );
                    pass.set_index_buffer(
                        scene.geometry.buffer(mesh.indices.slab).slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    binder.scatter(
                        pass,
                        scene,
                        camera_variant(material, r.mirrored, false),
                        r.material,
                        &r.raster[0].1,
                    )
                }) {
                    pass.draw_indexed(
                        mesh.indices.first..mesh.indices.first + mesh.count,
                        0,
                        chunk.range.clone(),
                    );
                }
                issued += 1;
            }
        }
        issued
    }
}

pub(crate) fn local_reaches(bounds: [Vec3; 2], clip: Mat4, light: (Vec3, f32)) -> bool {
    crate::view::population::within(bounds, light)
        && crate::view::culling::clip_intersects(bounds, clip)
}

impl Run {
    pub fn command_bytes(&self) -> u64 {
        self.reset.size()
    }

    pub fn reset(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.commands, 0, None);
        encoder.copy_buffer_to_buffer(&self.reset, 0, &self.commands, 0, self.reset.size());
    }
    pub fn issue(
        &self,
        scene: &Scene,
        binder: &mut Binder<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        phase: Phase,
        kind: GeometryPass,
        positions: &mut Option<u32>,
    ) -> usize {
        let material = scene.drawn_material(self.material);
        let variant = camera_variant(material, self.mirrored, false);
        let bound = binder.scatter(pass, scene, variant, self.material, &self.raster[0].1);
        if kind.binds_caster_positions(variant.alpha) {
            let p = scene.scatter.get(self.id).unwrap();
            let slab = scene.drawn_model(p.model).meshes[self.mesh].positions.slab;
            if *positions != Some(slab) {
                pass.set_bind_group(3, scene.geometry.positions_group(slab), &[]);
                *positions = Some(slab);
            }
        }
        if bound {
            let stride = bytes_of::<DrawInstance>(self.count);
            for i in 0..self.levels {
                let command = u64::from(i + u32::from(phase == Phase::Late) * self.levels);
                pass.set_vertex_buffer(
                    DRAW_INSTANCE_SLOT,
                    self.regions.slice(command * stride..(command + 1) * stride),
                );
                pass.draw_indirect(&self.commands, command * 16);
            }
        }
        self.levels as usize
    }
}
