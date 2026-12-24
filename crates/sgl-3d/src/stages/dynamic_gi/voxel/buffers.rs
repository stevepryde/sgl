//! Only section references and dirty bricks cross the CPU boundary.
//! Reuse the scene's retained geometry, materials and object group.
use super::pipelines::{FORMAT, Pipelines};
use crate::scene::mesh_ranges::MeshRanges;
use crate::shading::dynamic_gi::*;
use bytemuck::{Pod, Zeroable};
use wgpu::{BindingResource, BufferUsages as U, TextureUsages as T};

const BATCH: u32 = 64; // 256-byte aligned dynamic storage offsets (1024 B).
pub(crate) const CULL_WIDTH: u32 = 64;
pub(crate) const MIP_WIDTH: u32 = 4;
pub(crate) const SUM_WORDS: u32 = 20;
const WINDOW: u64 = (BATCH as usize * size_of::<DirtyBrick>()) as u64;
const LARGE_JOB_CAPACITY: u64 = 65536;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DirtyBrick {
    pub base: [u32; 3],
    pub cascade: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SectionRef {
    pub object: u32,
    pub mesh: u32,
    pub section: u32,
    pub displaced: u32,
}
impl SectionRef {
    pub fn of(
        object: u32,
        mesh: u32,
        ranges: &MeshRanges,
        displaced: u32,
    ) -> impl Iterator<Item = Self> {
        (0..ranges.section_count()).map(move |section| Self {
            object,
            mesh,
            section,
            displaced,
        })
    }
}

/// Two 16-byte aligned GPU-generated WebGPU dispatch records: triangle chunks
/// at byte offset 0 and large-triangle 8x8 workgroups at byte offset 16.
#[repr(C)]
pub(crate) struct VoxelDispatches {
    pub tri_x: u32,
    pub tri_y: u32,
    pub tri_z: u32,
    pub pad0: u32,
    pub large_x: u32,
    pub large_y: u32,
    pub large_z: u32,
    pub pad1: u32,
}

// At most 2 * 64 * 8192 chunk jobs (8 MiB plus header). Only section
// inputs are retained per batch.
pub(crate) const SECTION_BATCH: usize = 8192;
struct SectionBatch {
    sections: wgpu::Buffer,
    structure: wgpu::BindGroup,
    cull: wgpu::BindGroup,
}

pub(crate) struct Buffers {
    grid: Grid,
    pub uniform: wgpu::Buffer,
    dirty: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    dispatch_group: wgpu::BindGroup,
    lists: wgpu::BindGroup,
    batches: Vec<SectionBatch>,
    pub surfaces: wgpu::Buffer,
    pub counts: wgpu::Buffer,
    pub atlases: Vec<Atlas>,
    pub occupied: wgpu::Buffer,
    pub indirect: wgpu::Buffer,
    scan: wgpu::BindGroup,
}
impl Buffers {
    pub fn new(
        device: &wgpu::Device,
        p: &Pipelines,
        grid: Grid,
        section_capacity: usize,
        retained: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)>,
    ) -> Self {
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = U::STORAGE | U::COPY_DST;
        let uniform = buffer(
            "voxel grid",
            size_of::<VoxelGiUniform>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let cells = grid.n.pow(3) * grid.count;
        let batches = (cells / BRICK.pow(3)).div_ceil(BATCH);
        let dirty = buffer("dirty bricks", u64::from(batches) * WINDOW, input);

        let dispatch = buffer(
            "voxel intersection dispatch",
            size_of::<VoxelDispatches>() as u64,
            U::STORAGE | U::INDIRECT,
        );
        let jobs = buffer(
            "voxel section intersections",
            8 + 16 * u64::from(BATCH) * section_capacity.clamp(1, SECTION_BATCH) as u64,
            U::STORAGE,
        );
        let large_jobs = buffer(
            "voxel large triangles",
            8 + 8 * LARGE_JOB_CAPACITY,
            U::STORAGE,
        );
        let scratch = buffer(
            "voxel batch sums",
            u64::from(BATCH * BRICK.pow(3) * FACES * SUM_WORDS * 4),
            U::STORAGE,
        );
        let (surfaces, counts, occupied) = retained.unwrap_or_else(|| {
            (
                buffer(
                    "toroidal surfaces",
                    u64::from(cells) * size_of::<VoxelSurface>() as u64,
                    input | U::COPY_SRC,
                ),
                buffer(
                    "GI brick counts",
                    u64::from(cells / BRICK.pow(3)) * 4,
                    U::STORAGE,
                ),
                buffer(
                    "GI occupied faces",
                    8 + u64::from(cells * FACES) * 4 + u64::from(cells * FACES / 64) * 8,
                    U::STORAGE | U::COPY_SRC | U::COPY_DST,
                ),
            )
        });
        let group = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        fn entry(binding: u32, resource: BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource }
        }
        let window = || {
            entry(
                1,
                BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &dirty,
                    offset: 0,
                    size: wgpu::BufferSize::new(WINDOW),
                }),
            )
        };
        let batches: Vec<_> = (0..section_capacity)
            .step_by(SECTION_BATCH)
            .map(|start| {
                let count = (section_capacity - start).min(SECTION_BATCH);
                let sections = buffer(
                    "voxel mesh sections",
                    4 + (count * size_of::<SectionRef>()) as u64,
                    input,
                );
                let structure = group(
                    "voxel structure",
                    &p.structure,
                    &[
                        entry(0, uniform.as_entire_binding()),
                        window(),
                        entry(2, scratch.as_entire_binding()),
                        entry(4, sections.as_entire_binding()),
                        entry(6, jobs.as_entire_binding()),
                        entry(7, large_jobs.as_entire_binding()),
                    ],
                );
                let cull = group(
                    "voxel sections",
                    &p.cull_layout,
                    &[
                        entry(0, uniform.as_entire_binding()),
                        window(),
                        entry(4, sections.as_entire_binding()),
                        entry(6, jobs.as_entire_binding()),
                    ],
                );
                SectionBatch {
                    sections,
                    structure,
                    cull,
                }
            })
            .collect();
        let dispatch_group = group(
            "voxel dispatch",
            &p.dispatch_layout,
            &[
                entry(0, uniform.as_entire_binding()),
                window(),
                entry(3, counts.as_entire_binding()),
                entry(6, jobs.as_entire_binding()),
                entry(7, large_jobs.as_entire_binding()),
                entry(9, dispatch.as_entire_binding()),
            ],
        );
        let lists = group(
            "voxel resolve",
            &p.lists,
            &[
                entry(0, uniform.as_entire_binding()),
                window(),
                entry(2, scratch.as_entire_binding()),
                entry(3, counts.as_entire_binding()),
                entry(5, surfaces.as_entire_binding()),
                entry(8, occupied.as_entire_binding()),
            ],
        );
        let indirect = buffer(
            "GI face dispatch",
            12,
            U::STORAGE | U::COPY_DST | U::INDIRECT,
        );
        let scan = group(
            "GI occupied faces",
            &p.scan,
            &[
                entry(0, uniform.as_entire_binding()),
                entry(6, counts.as_entire_binding()),
                entry(4, occupied.as_entire_binding()),
                entry(5, indirect.as_entire_binding()),
            ],
        );
        let mut atlases = Vec::<Atlas>::new();
        let low = grid.count == 3;
        let mut direct_target = None;
        for index in 0..if low { 2 } else { 3 } {
            let atlas = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("directional voxel radiance"),
                size: grid.extent(0),
                mip_level_count: MIPS + 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: T::TEXTURE_BINDING | T::STORAGE_BINDING | T::COPY_SRC | T::COPY_DST,
                view_formats: &[],
            });
            let view = atlas.create_view(&Default::default());
            let levels: [_; MIPS as usize + 1] = std::array::from_fn(|i| {
                atlas.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: i as u32,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            });
            let base = group(
                "voxel publication",
                &p.base,
                &[
                    entry(0, uniform.as_entire_binding()),
                    entry(1, surfaces.as_entire_binding()),
                    entry(2, BindingResource::TextureView(&levels[0])),
                ],
            );
            let mips = std::array::from_fn(|i| {
                group(
                    "voxel reduction",
                    &p.mip,
                    &[
                        entry(2, BindingResource::TextureView(&levels[i + 1])),
                        entry(3, BindingResource::TextureView(&levels[i])),
                    ],
                )
            });

            // Low never reads opacity. Bind the disjoint mip 1.
            // Other tiers read the pending atlas and write immutable slot 0.
            if !low && index == 0 {
                direct_target = Some(levels[0].clone());
            }
            let direct = if low || index != 0 {
                Some(group(
                    "direct",
                    &p.injection,
                    &[
                        entry(1, surfaces.as_entire_binding()),
                        entry(
                            2,
                            BindingResource::TextureView(
                                direct_target.as_ref().unwrap_or(&levels[0]),
                            ),
                        ),
                        entry(
                            3,
                            BindingResource::TextureView(if low { &levels[1] } else { &view }),
                        ),
                        entry(4, occupied.as_entire_binding()),
                    ],
                ))
            } else {
                None
            };
            let propagate = if index > 0 && grid.count != 3 {
                Some(group(
                    "propagate",
                    &p.gather,
                    &[
                        entry(1, surfaces.as_entire_binding()),
                        entry(2, BindingResource::TextureView(&levels[0])),
                        entry(3, BindingResource::TextureView(&atlases[0].view)),
                        entry(4, occupied.as_entire_binding()),
                    ],
                ))
            } else {
                None
            };
            atlases.push(Atlas {
                axes: buffer("published GI sky", 96, U::COPY_DST | U::COPY_SRC),
                view,
                base,
                mips,
                direct,
                propagate,
            });
        }
        Self {
            grid,
            uniform,
            dirty,
            dispatch,
            dispatch_group,
            lists,
            batches,
            surfaces,
            counts,
            atlases,
            occupied,
            indirect,
            scan,
        }
    }

    /// Upload a frame's unique dirty bricks and current contributors once.
    /// Even with no contributors, resolve clears the entire dirty region.
    pub fn upload(
        &self,
        queue: &wgpu::Queue,
        placement: &Placement,
        dirty: &[DirtyBrick],
        sections: &[SectionRef],
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&placement.uniform));
        if dirty.is_empty() {
            return;
        }
        queue.write_buffer(&self.dirty, 0, bytemuck::cast_slice(dirty));
        for (batch, chunk) in self.batches.iter().zip(sections.chunks(SECTION_BATCH)) {
            queue.write_buffer(
                &batch.sections,
                0,
                bytemuck::bytes_of(&(chunk.len() as u32)),
            );
            queue.write_buffer(&batch.sections, 4, bytemuck::cast_slice(chunk));
        }
    }
    pub fn rebuild(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        p: &Pipelines,
        scene: &wgpu::BindGroup,
        maps: Option<&wgpu::BindGroup>,
        dirty: u32,
        sections: usize,
    ) {
        for batch in 0..dirty.div_ceil(BATCH) {
            let bricks = (dirty - batch * BATCH).min(BATCH);
            let window = [batch * WINDOW as u32];
            for (index, start) in (0..sections).step_by(SECTION_BATCH).enumerate() {
                if index != 0 {
                    pass.set_pipeline(&p.reset_section);
                    pass.set_bind_group(0, &self.dispatch_group, &window);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                let inputs = &self.batches[index];
                pass.set_pipeline(&p.cull);
                pass.set_bind_group(0, &inputs.cull, &window);
                pass.set_bind_group(1, scene, &[]);
                let count = (sections - start).min(SECTION_BATCH) as u32;
                pass.dispatch_workgroups(count.div_ceil(CULL_WIDTH), bricks, 1);
                pass.set_pipeline(&p.prepare_tri);
                pass.set_bind_group(0, &self.dispatch_group, &window);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(0, &inputs.structure, &window);
                pass.set_pipeline(&p.build);
                if let Some(maps) = maps {
                    pass.set_bind_group(2, maps, &[]);
                }
                pass.dispatch_workgroups_indirect(&self.dispatch, 0);
                pass.set_pipeline(&p.prepare_large);
                pass.set_bind_group(0, &self.dispatch_group, &window);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(0, &inputs.structure, &window);
                pass.set_pipeline(&p.build_large);
                if let Some(maps) = maps {
                    pass.set_bind_group(2, maps, &[]);
                }
                pass.dispatch_workgroups_indirect(&self.dispatch, 16);
            }
            pass.set_bind_group(0, &self.dispatch_group, &window);
            pass.set_pipeline(&p.reset);
            pass.dispatch_workgroups(1, bricks, 1);
            pass.set_bind_group(0, &self.lists, &window);
            pass.set_pipeline(&p.resolve);
            pass.dispatch_workgroups(BRICK, bricks, 1);
        }
    }
    pub fn compact(&self, pass: &mut wgpu::ComputePass<'_>, p: &Pipelines) {
        pass.set_pipeline(&p.compact);
        pass.set_bind_group(0, &self.scan, &[]);
        let n = self.grid.n / BRICK;
        pass.dispatch_workgroups(n, n * self.grid.count, n);
    }
    pub fn clear(&self, pass: &mut wgpu::ComputePass<'_>, p: &Pipelines, index: usize) {
        pass.set_pipeline(&p.clear);
        pass.set_bind_group(0, &self.atlases[index].base, &[]);
        self.dispatch(pass, 0);
    }
    pub fn opacity(&self, pass: &mut wgpu::ComputePass<'_>, p: &Pipelines, index: usize) {
        pass.set_pipeline(&p.publish);
        pass.set_bind_group(0, &self.atlases[index].base, &[]);
        self.dispatch(pass, 0);
    }
    pub fn filter(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        p: &Pipelines,
        index: usize,
        publish: bool,
    ) {
        pass.set_pipeline(&p.reduce);
        let [first, second, third, mask] = &self.atlases[index].mips;
        for (i, group) in [first, second, third].into_iter().enumerate() {
            pass.set_bind_group(0, group, &[]);
            self.dispatch(pass, i as u32 + 1);
        }
        // The immutable direct field is only sampled by diffuse cones.
        if !publish {
            return;
        }
        pass.set_pipeline(&p.mask);
        pass.set_bind_group(0, mask, &[]);
        let side = self.grid.n >> MIPS;
        pass.dispatch_workgroups(
            side.div_ceil(MIP_WIDTH),
            (side * self.grid.count).div_ceil(MIP_WIDTH),
            side.div_ceil(MIP_WIDTH),
        );
    }
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, mip: u32) {
        let size = self.grid.extent(mip);
        pass.dispatch_workgroups(
            size.width.div_ceil(MIP_WIDTH),
            size.height.div_ceil(MIP_WIDTH),
            size.depth_or_array_layers.div_ceil(MIP_WIDTH),
        );
    }
}

pub(crate) struct Atlas {
    pub axes: wgpu::Buffer,
    pub view: wgpu::TextureView,
    base: wgpu::BindGroup,
    mips: [wgpu::BindGroup; MIPS as usize],
    pub direct: Option<wgpu::BindGroup>,
    pub propagate: Option<wgpu::BindGroup>,
}
