//! DiligentFX SSAO temporal accumulation; private to the opaque stage.
use crate::view::compile::{Creation, Creator};
use crate::{
    settings::AmbientOcclusionQuality,
    view::{
        cached_group::CachedGroup,
        history::{HistoryFrame, Kept, StageRun},
        targets::{AMBIENT_VISIBILITY_FORMAT, AmbientVisibility},
    },
};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [u32; 2],
    jitter_delta: [f32; 2],
    depth_unpack: [f32; 2],
    reset: u32,
    padding: u32,
}
/// What a frame keeps of each pixel, in the formats its two targets take
/// (`Kept` in temporal.wgsl): the accumulated visibility and bent normal in
/// one ambient visibility word (`R32Uint`), which is also the stage's
/// output, and the packed `(view_depth_bits, anti_lag_chart)` pair
/// (`Rg32Uint`). Twelve bytes a pixel (24 B/px for the pair).
const VISIBILITY_FORMAT: wgpu::TextureFormat = AMBIENT_VISIBILITY_FORMAT;
const DEPTH_CHART_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
/// One half of the history pair.
struct History {
    visibility: wgpu::TextureView,
    depth_chart: wgpu::TextureView,
}
struct Targets {
    size: [u32; 2],
    history: [History; 2],
    /// The half the last encoded frame wrote.
    current: usize,
}
static TEMPORAL_MODULE: crate::shading::Module = crate::shading::Module {
    name: "ao_temporal",
    source: sgl_post_fx::embed_wgsl!("temporal.wgsl"),
    deps: &[
        &super::XE_GTAO_KERNELS,
        &super::AO_WORKING,
        &crate::shading::AMBIENT_VISIBILITY,
    ],
};

pub(super) struct Temporal {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pipeline: wgpu::ComputePipeline,
    /// Fused denoise + temporal pipelines sharing `fused_groups`'s explicit
    /// layout, without and with bent normals (`BENT_NORMALS`), each `[0]`
    /// full-rate (Low / tiny), `[1]` packed checkerboard (Medium / High /
    /// Ultra >= 16px).
    fused_pipelines: [[wgpu::ComputePipeline; 2]; 2],
    #[cfg(all(test, not(target_arch = "wasm32")))]
    groups: [CachedGroup; 2],
    fused_groups: [CachedGroup; 2],
    params: wgpu::Buffer,
    targets: Option<Targets>,
    /// The run, quality and radius of the last finished frame's
    /// accumulation; another quality or radius restarts it.
    history: Kept<(StageRun, AmbientOcclusionQuality, f32)>,
}
impl Temporal {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        #[cfg(all(test, not(target_arch = "wasm32")))]
        self.groups.iter_mut().for_each(CachedGroup::forget);
        self.fused_groups.iter_mut().for_each(CachedGroup::forget);
    }

    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AO temporal accumulation"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&TEMPORAL_MODULE]).into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("AO temporal bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Params>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: VISIBILITY_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: DEPTH_CHART_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("AO temporal pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let make_fused = |label, checkerboard: bool, bent: bool| {
            let constants = [
                ("CHECKERBOARD", f64::from(u8::from(checkerboard))),
                ("BENT_NORMALS", f64::from(u8::from(bent))),
            ];
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("resolve_from_working"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    zero_initialize_workgroup_memory: true,
                },
                cache: None,
            })
        };
        let fused = Creation::array([
            Creation::array([
                make_fused("AO fused denoise + temporal (full)", false, false),
                make_fused("AO fused denoise + temporal (checkerboard)", true, false),
            ]),
            Creation::array([
                make_fused("AO fused denoise + temporal (full, bent)", false, true),
                make_fused(
                    "AO fused denoise + temporal (checkerboard, bent)",
                    true,
                    true,
                ),
            ]),
        ]);
        let params = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("AO temporal parameters"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        #[cfg(all(test, not(target_arch = "wasm32")))]
        {
            let pipeline = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("AO temporal accumulation"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("resolve"),
                compilation_options: Default::default(),
                cache: None,
            });
            pipeline
                .zip(fused)
                .map(move |(pipeline, fused_pipelines)| Self {
                    groups: std::array::from_fn(|_| CachedGroup::new(bind_group_layout.clone())),
                    fused_groups: std::array::from_fn(|_| {
                        CachedGroup::new(bind_group_layout.clone())
                    }),
                    pipeline,
                    fused_pipelines,
                    params,
                    targets: None,
                    history: Kept::default(),
                })
        }
        #[cfg(not(all(test, not(target_arch = "wasm32"))))]
        {
            fused.map(move |fused_pipelines| Self {
                fused_groups: std::array::from_fn(|_| CachedGroup::new(bind_group_layout.clone())),
                fused_pipelines,
                params,
                targets: None,
                history: Kept::default(),
            })
        }
    }
    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }
    /// The visibility the last encoded frame accumulated.
    pub fn output(&self) -> Option<AmbientVisibility<'_>> {
        let targets = self.targets.as_ref()?;
        Some(AmbientVisibility {
            view: &targets.history[targets.current].visibility,
            half: targets.current,
        })
    }
    /// The bytes the targets it holds take, both halves.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn bytes(&self) -> Option<u64> {
        let targets = self.targets.as_ref()?;
        let bytes = |view: &wgpu::TextureView| {
            let texture = view.texture();
            let texel = texture.format().block_copy_size(None)?;
            Some(u64::from(texture.width()) * u64::from(texture.height()) * u64::from(texel))
        };
        targets
            .history
            .iter()
            .flat_map(|half| [&half.visibility, &half.depth_chart])
            .map(bytes)
            .sum()
    }
    /// Encodes temporal accumulation from pre-denoised `0..255` visibility
    /// without bent normals (used directly by temporal unit tests).
    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ao: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        // `resolve` reads no bent normals; `ao` fills their binding.
        self.encode_inner(
            device,
            queue,
            encoder,
            (ao, Some(ao)),
            depth,
            motion,
            history,
            quality,
            radius,
            timing,
            false,
        );
    }

    /// Encodes fused spatial XeGTAO denoise + temporal accumulation directly
    /// from `main_pass`'s packed `working` buffer and its bent normals where
    /// it computed them (`bent`), eliminating the separate denoise pass and
    /// intermediate `output` texture roundtrip.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_from_working(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        working: &wgpu::TextureView,
        bent: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        self.encode_inner(
            device,
            queue,
            encoder,
            (working, bent),
            depth,
            motion,
            history,
            quality,
            radius,
            timing,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (input, bent): (&wgpu::TextureView, Option<&wgpu::TextureView>),
        depth: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
        timing: Option<&crate::timing::GpuTiming>,
        fused: bool,
    ) {
        let size = [depth.texture().width(), depth.texture().height()];
        let resized = self.targets.as_ref().is_none_or(|t| t.size != size);
        if resized {
            let make = |name, format| {
                crate::view::targets::target_with_usage(
                    device,
                    name,
                    size,
                    format,
                    wgpu::TextureUsages::STORAGE_BINDING,
                )
            };
            self.targets = Some(Targets {
                size,
                history: std::array::from_fn(|_| History {
                    visibility: make("AO accumulated visibility", VISIBILITY_FORMAT),
                    depth_chart: make("AO history depth+chart", DEPTH_CHART_FORMAT),
                }),
                current: 0,
            });
            self.history.forget();
        }
        // History continues from the last finished frame where the pass ran
        // at this quality and radius (F-4, AO-10).
        let last = self.history.last();
        let continues = history.valid && last.is_some_and(|&(_, q, r)| q == quality && r == radius);
        let run = StageRun::after(last.map(|(run, ..)| run), continues);
        self.history.leave((run, quality, radius));
        let reset = run.count == 0;
        let current = run.current;
        let previous = history.previous_camera.unwrap_or(history.camera);
        let params = Params {
            size,
            jitter_delta: [
                (previous.jitter[0] - history.camera.jitter[0]) * 0.5,
                (history.camera.jitter[1] - previous.jitter[1]) * 0.5,
            ],
            depth_unpack: [
                history.camera.projection.w_axis.z,
                history.camera.projection.z_axis.z,
            ],
            reset: u32::from(reset),
            padding: 0,
        };
        crate::counters::write_buffer(queue, &self.params, 0, bytemuck::bytes_of(&params));
        let t = self.targets.as_mut().unwrap();
        t.current = current;
        let (previous, kept) = (&t.history[1 - current], &t.history[current]);
        let checkerboard = super::use_checkerboard(size, quality);
        // Without bent normals the pass reads none: `input` fills the binding.
        let (bent_normals, bent) = bent.map_or((false, input), |bent| (true, bent));
        let (pipeline, cached, label) = if fused {
            (
                &self.fused_pipelines[usize::from(bent_normals)][usize::from(checkerboard)],
                &mut self.fused_groups[current],
                "AO fused denoise + temporal accumulation",
            )
        } else {
            #[cfg(all(test, not(target_arch = "wasm32")))]
            {
                (
                    &self.pipeline,
                    &mut self.groups[current],
                    "AO temporal accumulation",
                )
            }
            #[cfg(not(all(test, not(target_arch = "wasm32"))))]
            {
                unreachable!("non-fused temporal resolve is test-only")
            }
        };
        let group = cached.get(
            device,
            label,
            &[
                (0, self.params.as_entire_binding()),
                super::texture_entry(1, input),
                super::texture_entry(2, depth),
                super::texture_entry(3, motion),
                super::texture_entry(4, &previous.visibility),
                super::texture_entry(5, &previous.depth_chart),
                super::texture_entry(6, &kept.visibility),
                super::texture_entry(7, &kept.depth_chart),
                super::texture_entry(8, bent),
            ],
        );
        let workgroups = if fused {
            [size[0].div_ceil(16), size[1].div_ceil(8)]
        } else {
            size.map(|s| s.div_ceil(8))
        };
        super::dispatch(encoder, pipeline, group, workgroups, timing);
    }
}
