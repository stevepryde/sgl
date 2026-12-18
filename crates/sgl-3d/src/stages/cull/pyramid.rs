//! The camera's depth pyramid, the cull stage's history (the architecture's
//! "GPU draw lists and occlusion culling"): R32Float levels whose texels
//! hold the farthest opaque depth they cover, built from the opaque depth by
//! Bevy 9d12036's port of AMD's single-pass downsampler (pyramid.wgsl; the
//! sizes and dispatches of `ViewDepthPyramid`, crates/bevy_core_pipeline/
//! src/mip_generation/experimental/depth.rs 557-612 and 683-698). Devices
//! with six or more storage textures a stage run two 6-output passes; devices
//! at WebGPU's four-storage-texture floor run up to three 4-output passes
//! (`SUPPORTED_STORAGE_TEXTURES`).
use crate::view::cached_group::Alternating;
use crate::view::compile::{Creation, Creator};

pub(crate) static PYRAMID: crate::shading::Module = crate::shading::Module {
    name: "depth_pyramid",
    source: sgl_post_fx::embed_wgsl!("pyramid.wgsl"),
    deps: &[],
};
/// The entry points the pyramid's pipelines are created with.
pub(crate) const DOWNSAMPLE_DEPTH_FIRST_ENTRY: &str = "downsample_depth_first";
pub(crate) const DOWNSAMPLE_DEPTH_SECOND_ENTRY: &str = "downsample_depth_second";
pub(crate) const DOWNSAMPLE_DEPTH_FIRST_FOUR_ENTRY: &str = "downsample_depth_first_four";
pub(crate) const DOWNSAMPLE_DEPTH_NEXT_FOUR_ENTRY: &str = "downsample_depth_next_four";

/// The minimum storage textures a stage must bind to build the pyramid: four
/// (WebGPU's core floor), using three 4-level passes; devices with six or more
/// run the two 6-level passes (`WIDE_STORAGE_TEXTURES`).
pub(crate) const SUPPORTED_STORAGE_TEXTURES: u32 = 4;
const WIDE_STORAGE_TEXTURES: u32 = 6;
/// The levels the passes write: Bevy's `DEPTH_PYRAMID_MIP_COUNT`, whose
/// first level is at most 2048 texels a side (a render size of at most
/// 4095 pixels a side).
const MOST_LEVELS: u32 = 12;
/// The levels the first pass writes in the wide (6-output) and portable
/// (4-output) variants.
const FIRST_PASS_LEVELS: u32 = 6;
const FOUR_PASS_LEVELS: u32 = 4;
/// The virtual/sampled source texels a workgroup reduces along each axis.
const PASS_TEXELS: u32 = 64;

/// The size of the first level of a pyramid over a depth of `size`: each
/// side rounded down to a power of two, as Bevy's `previous_power_of_two`.
pub(crate) fn first_level(size: [u32; 2]) -> [u32; 2] {
    size.map(|side| 1 << (31 - side.max(1).leading_zeros()))
}

/// The levels of a pyramid whose first level is `first`: down to one texel
/// on its longer side.
fn levels(first: [u32; 2]) -> u32 {
    32 - first[0].max(first[1]).leading_zeros()
}

/// The levels the two passes build whole: all of them while the first is
/// at most 2048 texels a side, else only the first pass's, since the second
/// reduces 64×64 texels of its last level.
fn complete_levels(first: [u32; 2]) -> u32 {
    let levels = levels(first);
    if levels <= MOST_LEVELS {
        levels
    } else {
        FIRST_PASS_LEVELS
    }
}

/// A pyramid over a depth of one render size.
pub(crate) struct Pyramid {
    /// The render size it was made for.
    size: [u32; 2],
    /// Every level, which the cull samples.
    all: wgpu::TextureView,
    /// Each level the passes write, at most `MOST_LEVELS`.
    mips: Vec<wgpu::TextureView>,
    /// The levels the cull may read: those the passes build whole.
    complete: u32,
    /// `PyramidConstants`: three aligned slots holding the level count for
    /// pass 0 (`complete`), pass 1 (`complete - 4`, clamped to 4), and pass 2
    /// (`complete - 8`, clamped to 4).
    constants: wgpu::Buffer,
    constants_stride: u64,
    /// The passes' groups over the depth they were made for (up to 3 dispatches).
    groups: Alternating<wgpu::TextureView, [Option<wgpu::BindGroup>; 3]>,
}

impl Pyramid {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.groups.forget();
    }

    /// Every level, as the cull binds it.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.all
    }

    /// The levels the occlusion test may read.
    pub fn complete(&self) -> u32 {
        self.complete
    }

    /// The pyramid's texture, which tests read back.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn texture(&self) -> &wgpu::Texture {
        self.all.texture()
    }
}

/// The downsample's pipelines and what every pyramid's groups share.
pub(crate) struct Builder {
    wide: bool,
    layouts: [wgpu::BindGroupLayout; 2],
    pipelines: [wgpu::ComputePipeline; 2],
    sampler: wgpu::Sampler,
    /// A 1×1 R32Float storage view for each level binding of a pass, bound
    /// where a small pyramid does not have that level, as Bevy binds its
    /// dummy texture; never written, since the passes stop at the
    /// pyramid's levels. One each, not one shared: WebGPU refuses a
    /// dispatch whose group binds one texture at two writable bindings
    /// ("Encoder bind groups alias a writable resource", #1067). The passes
    /// dispatch apart, so they share them.
    stand_ins: [wgpu::TextureView; LEVELS_A_PASS],
}

/// The most level bindings of a single pass (wide mode).
const LEVELS_A_PASS: usize = FIRST_PASS_LEVELS as usize;

impl Builder {
    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let wide = creator
            .device()
            .limits()
            .max_storage_textures_per_shader_stage
            >= WIDE_STORAGE_TEXTURES;
        Self::new_with_mode(creator, wide)
    }

    pub(crate) fn new_with_mode(creator: &Creator<'_>, wide: bool) -> Creation<Self> {
        let device = creator.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("depth pyramid"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&PYRAMID]).into()),
        });
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::R32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let constants = wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let outputs = if wide {
            FIRST_PASS_LEVELS
        } else {
            FOUR_PASS_LEVELS
        };
        let mut first: Vec<_> = (1..=outputs).map(storage).collect();
        first.extend([
            texture(0, wgpu::TextureSampleType::Depth),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
            constants,
        ]);
        let mut second: Vec<_> = (10..10 + outputs).map(storage).collect();
        second.extend([
            texture(9, wgpu::TextureSampleType::Float { filterable: false }),
            constants,
        ]);
        let layouts = [first, second].map(|entries| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("depth pyramid"),
                entries: &entries,
            })
        });
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some(entry),
                        bind_group_layouts: &[Some(layout)],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let entries = if wide {
            [DOWNSAMPLE_DEPTH_FIRST_ENTRY, DOWNSAMPLE_DEPTH_SECOND_ENTRY]
        } else {
            [
                DOWNSAMPLE_DEPTH_FIRST_FOUR_ENTRY,
                DOWNSAMPLE_DEPTH_NEXT_FOUR_ENTRY,
            ]
        };
        let pipelines = Creation::array([
            pipeline(&layouts[0], entries[0]),
            pipeline(&layouts[1], entries[1]),
        ]);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("depth pyramid source"),
            ..Default::default()
        });
        let stand_ins = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("depth pyramid stand-in level"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        pipelines.map(move |pipelines| Self {
            wide,
            layouts,
            pipelines,
            sampler,
            stand_ins,
        })
    }

    /// A pyramid over a depth of `size`.
    pub fn pyramid(device: &wgpu::Device, size: [u32; 2]) -> Pyramid {
        let first = first_level(size);
        let levels = levels(first);
        let complete = complete_levels(first);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth pyramid"),
            size: wgpu::Extent3d {
                width: first[0],
                height: first[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mips = (0..complete)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("depth pyramid level"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let stride = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(16);
        let mut bytes = vec![0u8; (stride * 3) as usize];
        let pass_counts = [
            complete,
            complete
                .saturating_sub(FOUR_PASS_LEVELS)
                .min(FOUR_PASS_LEVELS),
            complete
                .saturating_sub(2 * FOUR_PASS_LEVELS)
                .min(FOUR_PASS_LEVELS),
        ];
        for (slot, count) in pass_counts.into_iter().enumerate() {
            let at = slot * stride as usize;
            bytes[at..at + 4].copy_from_slice(&count.to_ne_bytes());
        }
        let constants = crate::counters::buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("depth pyramid constants"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        Pyramid {
            size,
            all: texture.create_view(&Default::default()),
            mips,
            complete,
            constants,
            constants_stride: stride,
            groups: Alternating::default(),
        }
    }

    /// Whether `pyramid` is for a depth of `size`.
    pub fn fits(pyramid: &Pyramid, size: [u32; 2]) -> bool {
        pyramid.size == size
    }

    /// Builds `pyramid` from `depth` in `encoder`: two 6-level passes on
    /// devices with at least six storage textures per stage, or up to three
    /// 4-level passes on WebGPU-floor devices.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pyramid: &mut Pyramid,
        depth: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("depth pyramid"),
            timestamp_writes: timing.and_then(|timing| timing.compute_pass("depth pyramid")),
        });
        self.record(device, &mut pass, pyramid, depth);
    }

    /// `encode`'s passes, recorded in `pass`.
    fn record(
        &self,
        device: &wgpu::Device,
        pass: &mut wgpu::ComputePass<'_>,
        pyramid: &mut Pyramid,
        depth: &wgpu::TextureView,
    ) {
        let mut kept = std::mem::take(&mut pyramid.groups);
        let groups = kept.get(
            |bound| bound == depth,
            || (depth.clone(), self.groups(device, pyramid, depth)),
        );
        // Bevy's virtual source: each side the next power of two above it.
        let virtual_size = pyramid.size.map(|side| (side + 1).next_power_of_two());
        pass.set_pipeline(&self.pipelines[0]);
        pass.set_bind_group(0, groups[0].as_ref().expect("pass 0 group"), &[]);
        pass.dispatch_workgroups(
            virtual_size[0].div_ceil(PASS_TEXELS),
            virtual_size[1].div_ceil(PASS_TEXELS),
            1,
        );
        if self.wide {
            if let Some(second) = groups[1].as_ref() {
                pass.set_pipeline(&self.pipelines[1]);
                pass.set_bind_group(0, second, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        } else {
            let first = first_level(pyramid.size);
            if let Some(second) = groups[1].as_ref() {
                let mip4 = first.map(|side| (side >> 3).max(1));
                pass.set_pipeline(&self.pipelines[1]);
                pass.set_bind_group(0, second, &[]);
                pass.dispatch_workgroups(
                    mip4[0].div_ceil(PASS_TEXELS),
                    mip4[1].div_ceil(PASS_TEXELS),
                    1,
                );
            }
            if let Some(third) = groups[2].as_ref() {
                let mip8 = first.map(|side| (side >> 7).max(1));
                pass.set_pipeline(&self.pipelines[1]);
                pass.set_bind_group(0, third, &[]);
                pass.dispatch_workgroups(
                    mip8[0].div_ceil(PASS_TEXELS),
                    mip8[1].div_ceil(PASS_TEXELS),
                    1,
                );
            }
        }
        pyramid.groups = kept;
    }

    fn constants_binding(pyramid: &Pyramid, slot: u64) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &pyramid.constants,
            offset: slot * pyramid.constants_stride,
            size: wgpu::BufferSize::new(16),
        })
    }

    /// Production writable-binding selection for one pass starting at
    /// `start_mip` (each missing level receives its own distinct stand-in,
    /// avoiding #1067 writable aliasing). Inspected directly by tests.
    fn written_views<'a>(
        &'a self,
        pyramid: &'a Pyramid,
        start_mip: usize,
    ) -> Vec<&'a wgpu::TextureView> {
        let outputs = if self.wide {
            FIRST_PASS_LEVELS as usize
        } else {
            FOUR_PASS_LEVELS as usize
        };
        (0..outputs)
            .map(|level| {
                pyramid
                    .mips
                    .get(start_mip + level)
                    .unwrap_or(&self.stand_ins[level])
            })
            .collect()
    }

    /// The passes' groups over `pyramid`'s levels and `depth`.
    fn groups(
        &self,
        device: &wgpu::Device,
        pyramid: &Pyramid,
        depth: &wgpu::TextureView,
    ) -> [Option<wgpu::BindGroup>; 3] {
        let view = wgpu::BindingResource::TextureView;
        let mut first_entries: Vec<_> = self
            .written_views(pyramid, 0)
            .into_iter()
            .enumerate()
            .map(|(level, target)| wgpu::BindGroupEntry {
                binding: level as u32 + 1,
                resource: view(target),
            })
            .collect();
        first_entries.extend([
            wgpu::BindGroupEntry {
                binding: 0,
                resource: view(depth),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: Self::constants_binding(pyramid, 0),
            },
        ]);
        let first = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("depth pyramid"),
            layout: &self.layouts[0],
            entries: &first_entries,
        }));

        let continuation = |start_mip: usize, const_slot: u64| {
            if pyramid.mips.len() <= start_mip {
                return None;
            }
            let sampled = &pyramid.mips[start_mip - 1];
            let mut entries: Vec<_> = self
                .written_views(pyramid, start_mip)
                .into_iter()
                .enumerate()
                .map(|(level, target)| wgpu::BindGroupEntry {
                    binding: level as u32 + 10,
                    resource: view(target),
                })
                .collect();
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: view(sampled),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: Self::constants_binding(pyramid, const_slot),
                },
            ]);
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("depth pyramid"),
                layout: &self.layouts[1],
                entries: &entries,
            }))
        };

        if self.wide {
            [first, continuation(FIRST_PASS_LEVELS as usize, 0), None]
        } else {
            [
                first,
                continuation(FOUR_PASS_LEVELS as usize, 1),
                continuation(2 * FOUR_PASS_LEVELS as usize, 2),
            ]
        }
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn pass_written<'a>(&'a self, pyramid: &'a Pyramid) -> Vec<Vec<&'a wgpu::TextureView>> {
        let outputs = if self.wide {
            FIRST_PASS_LEVELS as usize
        } else {
            FOUR_PASS_LEVELS as usize
        };
        let passes = if self.wide { 2 } else { 3 };
        (0..passes)
            .filter(|&pass| pass == 0 || pyramid.mips.len() > pass * outputs)
            .map(|pass| self.written_views(pyramid, pass * outputs))
            .collect()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "pyramid_tests.rs"]
mod tests;
