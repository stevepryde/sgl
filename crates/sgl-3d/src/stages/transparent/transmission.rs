//! The transmission copy: the composed frame with its mip chain, which the
//! transparent stage's draw onto it samples for the light transmitted
//! through a transmissive surface (`shading/transmission.wgsl`). It is made
//! in a frame whose blended list shows a transmissive material, on a device
//! of the Extended binding tier, before the blended draws onto the composed
//! frame, as three.js r185's WebGPU renderer copies its framebuffer, with
//! mips, before its transparent objects (src/nodes/display/
//! ViewportTextureNode.js 159-200, `viewportOpaqueMipTexture` 239-256;
//! commit 2431a09f, MIT, see `stages/post/smaa/LICENSE-three.txt`): the
//! render size in the composed frame's format (Rgba16Float), every level to
//! one texel, its first level read within `shading::SCENE_COLOR`'s bound.
//! It is allocated in the first frame that needs it, and again after a
//! resize, as heat distortion's snapshot is, and keeps no history.
//!
//! A render pass copies the frame into the first level, and one compute
//! pass builds the rest (D-174), where three.js draws a render pass a
//! level: each dispatch samples the level above its first and reduces
//! that, up to four levels a dispatch (`LEVELS_A_DISPATCH`), in workgroup
//! memory (transmission.wgsl). A level joins the dispatch of the level
//! above only where that level's sides are both even (`dispatches`), so
//! every level holds what three.js's filter gives it.
use crate::shading::gbuffer::COLOR;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Creation, Creator};
use crate::view::targets::{attachment, hold};
use std::ops::Range;

pub(crate) static COPY: crate::shading::Module = crate::shading::Module {
    name: "transmission_copy",
    source: sgl_post_fx::embed_wgsl!("transmission.wgsl"),
    deps: &[&crate::shading::FULLSCREEN_VS, &crate::shading::SCENE_COLOR],
};
/// The entry points the copy's pipelines are created with: the first
/// level's copy, beside `shading::FULLSCREEN_VS_ENTRY`, and the dispatches
/// that build the further levels.
pub(crate) const COPY_FS_ENTRY: &str = "transmission_copy_fs";
pub(crate) const DOWNSAMPLE_ENTRY: &str = "transmission_downsample_cs";

/// The levels a dispatch writes at most: the storage textures a stage binds
/// under WebGPU's default limits (`maxStorageTexturesPerShaderStage`),
/// S3D-1's floor.
const LEVELS_A_DISPATCH: u32 = 4;
/// transmission.wgsl's `TRANSMISSION_TILE`: the texels a side of a
/// dispatch's first level a workgroup holds.
const TILE: u32 = 8;

/// Tests read the copy back.
#[cfg(test)]
const COPY_READBACK: wgpu::TextureUsages = wgpu::TextureUsages::COPY_SRC;
#[cfg(not(test))]
const COPY_READBACK: wgpu::TextureUsages = wgpu::TextureUsages::empty();

pub(crate) struct Transmission {
    /// The dispatches' group layout: the level sampled, its sampler and
    /// the levels written.
    layout: wgpu::BindGroupLayout,
    copy: wgpu::RenderPipeline,
    downsample: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    /// A 1×1 storage view for each level after its first that a dispatch
    /// does not write, each a texture of its own: WebGPU refuses a dispatch
    /// whose group binds one writable texture twice.
    stand_ins: [wgpu::TextureView; LEVELS_A_DISPATCH as usize - 1],
    levels: Option<Levels>,
    /// The group binding the composed frame the first level copies, kept
    /// while the targets keep that frame (AR-14).
    source: CachedGroup,
}

/// The copy's texture, every level of it, its first level's attachment,
/// and each dispatch's group, which binds the level above its first and
/// the levels it writes, with its workgroups.
struct Levels {
    view: wgpu::TextureView,
    first: wgpu::TextureView,
    dispatches: Vec<(wgpu::BindGroup, [u32; 2])>,
}

/// The sides of level `level` of a copy of `size`.
fn sides(size: wgpu::Extent3d, level: u32) -> [u32; 2] {
    [size.width, size.height].map(|side| (side >> level).max(1))
}

/// The levels each dispatch writes of a copy of `size` with `count` levels,
/// in order from the second level: a level joins the dispatch of the level
/// above while that dispatch writes fewer than `LEVELS_A_DISPATCH` and the
/// level above has even sides, where its 2×2 mean is the bilinear tap at
/// the level's texel centres and no tap crosses a workgroup's tile.
fn dispatches(size: wgpu::Extent3d, count: u32) -> impl Iterator<Item = Range<u32>> {
    let mut start = 1;
    std::iter::from_fn(move || {
        if start >= count {
            return None;
        }
        let mut end = start + 1;
        while end < count
            && end - start < LEVELS_A_DISPATCH
            && sides(size, end - 1).iter().all(|side| side % 2 == 0)
        {
            end += 1;
        }
        let levels = start..end;
        start = end;
        Some(levels)
    })
}

impl Transmission {
    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let source_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("transmission copy source"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: COLOR,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("transmission copy levels"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage(2),
                storage(3),
                storage(4),
                storage(5),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("transmission copy"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&COPY]).into()),
        });
        let pipeline_layout = |label, layout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            })
        };
        let copy = creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("transmission copy"),
            layout: Some(&pipeline_layout("transmission copy", &source_layout)),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(crate::shading::FULLSCREEN_VS_ENTRY),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(COPY_FS_ENTRY),
                compilation_options: Default::default(),
                targets: &[Some(COLOR.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let downsample = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("transmission copy downsample"),
            layout: Some(&pipeline_layout("transmission copy downsample", &layout)),
            module: &module,
            entry_point: Some(DOWNSAMPLE_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("transmission copy downsample"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let stand_ins = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("transmission copy stand-in level"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: COLOR,
                    usage: wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let levels = None;
        let source = CachedGroup::new(source_layout);
        copy.zip(downsample).map(move |(copy, downsample)| Self {
            layout,
            copy,
            downsample,
            sampler,
            stand_ins,
            levels,
            source,
        })
    }

    /// Lets go of the copy and the group binding the composed frame, so
    /// that the targets a resize replaced live no longer (#1007); the next
    /// `encode` makes them again.
    pub fn release(&mut self) {
        self.levels = None;
        self.source.forget();
    }

    /// Copies `composed` (the composed frame) into the copy's first level,
    /// in a render pass, and builds its further levels, in one compute
    /// pass, allocating the copy at its size first where it has none of
    /// that size. Returns the copy, every level of it.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        composed: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        let size = composed.texture().size();
        let (layout, sampler, stand_ins) = (&self.layout, &self.sampler, &self.stand_ins);
        let levels = hold(&mut self.levels, Levels::texture, size, || {
            Levels::new(device, layout, sampler, stand_ins, size)
        });
        // The composed frame's group is kept while the targets keep it,
        // and made again when they replace it.
        let source = self.source.get(
            device,
            "transmission copy source",
            &[(0, wgpu::BindingResource::TextureView(composed))],
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transmission copy"),
                color_attachments: &[attachment(&levels.first)],
                timestamp_writes: timing.and_then(|t| t.render_pass("transmission copy")),
                ..Default::default()
            });
            pass.set_pipeline(&self.copy);
            pass.set_bind_group(0, source, &[]);
            pass.draw(0..3, 0..1);
        }
        // A frame of one texel has no further level.
        if !levels.dispatches.is_empty() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("transmission copy levels"),
                timestamp_writes: timing.and_then(|t| t.compute_pass("transmission copy")),
            });
            pass.set_pipeline(&self.downsample);
            for (group, workgroups) in &levels.dispatches {
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(workgroups[0], workgroups[1], 1);
            }
        }
        &levels.view
    }

    /// The dispatches `encode` records for the copy it holds: tests count
    /// them.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn dispatch_count(&self) -> Option<usize> {
        self.levels.as_ref().map(|levels| levels.dispatches.len())
    }
}

impl Levels {
    /// The copy's texture.
    fn texture(&self) -> &wgpu::Texture {
        self.view.texture()
    }

    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        stand_ins: &[wgpu::TextureView; LEVELS_A_DISPATCH as usize - 1],
        size: wgpu::Extent3d,
    ) -> Self {
        let count = size.max_mips(wgpu::TextureDimension::D2);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("transmission copy"),
            size,
            mip_level_count: count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | COPY_READBACK,
            view_formats: &[],
        });
        let level = |level| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let dispatches = dispatches(size, count)
            .map(|levels| {
                let view = wgpu::BindingResource::TextureView;
                // The levels the dispatch writes, a stand-in for each it
                // does not: never its first.
                let written: [_; LEVELS_A_DISPATCH as usize] = std::array::from_fn(|index| {
                    if levels.start + (index as u32) < levels.end {
                        level(levels.start + index as u32)
                    } else {
                        stand_ins[index - 1].clone()
                    }
                });
                let source = level(levels.start - 1);
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("transmission copy levels"),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: view(&source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: view(&written[0]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: view(&written[1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: view(&written[2]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: view(&written[3]),
                        },
                    ],
                });
                let workgroups = sides(size, levels.start).map(|side| side.div_ceil(TILE));
                (group, workgroups)
            })
            .collect();
        Self {
            view: texture.create_view(&Default::default()),
            first: level(0),
            dispatches,
        }
    }
}
