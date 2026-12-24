//! DiligentFX SSAO temporal accumulation; private to the opaque stage.
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::{
    settings::AmbientOcclusionQuality,
    view::{
        cached_group::CachedGroup,
        history::{HistoryFrame, Kept, StageRun},
        targets::AMBIENT_VISIBILITY_FORMAT,
    },
};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view: [[f32; 4]; 4],
    size: [u32; 2],
    jitter_delta: [f32; 2],
    depth_unpack: [f32; 2],
    ndc_mul: [f32; 2],
    ndc_add: [f32; 2],
    reset: u32,
    padding: u32,
}
/// What a frame keeps of each pixel, in the formats its two targets take
/// (`Kept` in temporal.wgsl): the accumulated visibility and bent normal in
/// one ambient visibility word (`R32Uint`), which is also the stage's
/// output, and the view depth with the anti-lag statistics in another
/// (`pack_depth_chart`). Eight bytes a pixel (16 B/px for the pair).
const VISIBILITY_FORMAT: wgpu::TextureFormat = AMBIENT_VISIBILITY_FORMAT;
const DEPTH_CHART_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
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
pub(crate) static TEMPORAL_MODULE: crate::shading::Module = crate::shading::Module {
    name: "ao_temporal",
    source: sgl_post_fx::embed_wgsl!("temporal.wgsl"),
    deps: &[
        &crate::shading::PRECISION_F32,
        &crate::shading::GBUFFER,
        &crate::shading::BILATERAL,
        &super::XE_GTAO_KERNELS,
        &super::AO_WORKING,
        &crate::shading::AMBIENT_VISIBILITY,
    ],
};

pub(super) struct Temporal {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pipeline: wgpu::ComputePipeline,
    module: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    /// Fused denoise/upsample + temporal pipelines sharing `fused_groups`'s
    /// explicit layout, indexed by `Evaluation`: `[0]` half-res bilateral
    /// upsample (Low >= 16px), `[1]` packed checkerboard (Medium/High/Ultra >= 16px),
    /// `[2]` full-rate (tiny < 16px). Unused variants compile lazily on first use.
    fused_pipelines: [Compiled<wgpu::ComputePipeline>; 3],
    #[cfg(all(test, not(target_arch = "wasm32")))]
    groups: [CachedGroup; 2],
    fused_groups: [CachedGroup; 2],
    params: wgpu::Buffer,
    /// The stage's `point_sampler`, which gathers the history's footprint.
    point_sampler: wgpu::Sampler,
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

    /// Releases private history targets and cached groups while AO is disabled.
    pub fn release_targets(&mut self) {
        self.targets = None;
        self.history.forget();
        self.forget_inputs();
    }

    fn make_fused(
        creator: &Creator<'_>,
        module: &wgpu::ShaderModule,
        pipeline_layout: &wgpu::PipelineLayout,
        evaluation: super::Evaluation,
    ) -> Creation<wgpu::ComputePipeline> {
        let (label, entry_point, constants): (&str, &str, &[(&str, f64)]) = match evaluation {
            super::Evaluation::Half => (
                "AO fused half-res upsample + temporal",
                "resolve_from_half",
                &[],
            ),
            super::Evaluation::Checkerboard => (
                "AO fused denoise + temporal (checkerboard)",
                "resolve_from_working",
                &[("CHECKERBOARD", 1.0)],
            ),
            super::Evaluation::Tiny => (
                "AO fused denoise + temporal (tiny)",
                "resolve_from_working",
                &[("CHECKERBOARD", 0.0)],
            ),
        };
        creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                zero_initialize_workgroup_memory: true,
            },
            cache: None,
        })
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        Self::new_for(creator, super::point_sampler(creator.device()), None)
    }

    /// Creates temporal accumulation, compiling only `initial_evaluation` when
    /// specified (or all three variants when `None`, e.g. in unit tests).
    pub fn new_for(
        creator: &Creator<'_>,
        point_sampler: wgpu::Sampler,
        initial_evaluation: Option<super::Evaluation>,
    ) -> Creation<Self> {
        let device = creator.device();
        let f16 = device.features().contains(wgpu::Features::SHADER_F16);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AO temporal accumulation"),
            source: wgpu::ShaderSource::Wgsl(
                crate::shading::compose_precision(&[&TEMPORAL_MODULE], f16).into(),
            ),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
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
        let fused: Creation<[Compiled<wgpu::ComputePipeline>; 3]> = match initial_evaluation {
            Some(evaluation) => Self::make_fused(creator, &module, &pipeline_layout, evaluation)
                .map(move |pipeline| {
                    let mut slots = [
                        Compiled::default(),
                        Compiled::default(),
                        Compiled::default(),
                    ];
                    slots[evaluation.index()] = Compiled::from(pipeline);
                    slots
                }),
            None => Creation::array([
                Self::make_fused(creator, &module, &pipeline_layout, super::Evaluation::Half),
                Self::make_fused(
                    creator,
                    &module,
                    &pipeline_layout,
                    super::Evaluation::Checkerboard,
                ),
                Self::make_fused(creator, &module, &pipeline_layout, super::Evaluation::Tiny),
            ])
            .map(|[half, checker, tiny]| {
                [
                    Compiled::from(half),
                    Compiled::from(checker),
                    Compiled::from(tiny),
                ]
            }),
        };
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
                    module,
                    pipeline_layout,
                    fused_pipelines,
                    params,
                    point_sampler,
                    targets: None,
                    history: Kept::default(),
                })
        }
        #[cfg(not(all(test, not(target_arch = "wasm32"))))]
        {
            fused.map(move |fused_pipelines| Self {
                fused_groups: std::array::from_fn(|_| CachedGroup::new(bind_group_layout.clone())),
                module,
                pipeline_layout,
                fused_pipelines,
                params,
                point_sampler,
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
    pub fn output(&self) -> Option<&wgpu::TextureView> {
        let targets = self.targets.as_ref()?;
        Some(&targets.history[targets.current].visibility)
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
        // `resolve` reads neither bent normals nor G-buffer normals; `ao` and
        // `motion` satisfy those non-filtering bindings.
        self.encode_inner(
            device,
            queue,
            None,
            &mut super::pass(encoder, timing),
            (ao, ao),
            depth,
            motion,
            motion,
            history,
            quality,
            radius,
            false,
        );
    }

    /// Encodes fused spatial XeGTAO denoise (or half-res bilateral
    /// reconstruction) + temporal accumulation directly from `main_pass`'s
    /// packed `working` buffer and its bent normals (`bent`), eliminating the
    /// separate denoise pass and intermediate `output` texture roundtrip. A
    /// dispatch of the frame's `pass`, after `main_pass`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_from_working(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        compiler: &Compiler,
        pass: &mut wgpu::ComputePass<'_>,
        working: &wgpu::TextureView,
        bent: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        normals: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
    ) {
        self.encode_inner(
            device,
            queue,
            Some(compiler),
            pass,
            (working, bent),
            depth,
            normals,
            motion,
            history,
            quality,
            radius,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        compiler: Option<&Compiler>,
        pass: &mut wgpu::ComputePass<'_>,
        (input, bent): (&wgpu::TextureView, &wgpu::TextureView),
        depth: &wgpu::TextureView,
        normals: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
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
        let radius = super::effective_radius(radius);
        let last = self.history.last();
        let continues = history.valid && last.is_some_and(|&(_, q, r)| q == quality && r == radius);
        let run = StageRun::after(last.map(|(run, ..)| run), continues);
        self.history.leave((run, quality, radius));
        let reset = run.count == 0;
        let current = run.current;
        let previous = history.previous_camera.unwrap_or(history.camera);
        let (ndc_mul, ndc_add) = super::ray_reconstruction(
            history.camera.projection.to_cols_array_2d(),
            history.camera.jitter.map(|j| j * 0.5),
        );
        let params = Params {
            view: history.camera.view.to_cols_array_2d(),
            size,
            jitter_delta: [
                (previous.jitter[0] - history.camera.jitter[0]) * 0.5,
                (history.camera.jitter[1] - previous.jitter[1]) * 0.5,
            ],
            depth_unpack: [
                history.camera.projection.w_axis.z,
                history.camera.projection.z_axis.z,
            ],
            ndc_mul,
            ndc_add,
            reset: u32::from(reset),
            padding: 0,
        };
        crate::counters::write_buffer(queue, &self.params, 0, bytemuck::bytes_of(&params));
        let t = self.targets.as_mut().unwrap();
        t.current = current;
        let (previous, kept) = (&t.history[1 - current], &t.history[current]);
        let evaluation = super::Evaluation::of(size, quality);
        let (pipeline, cached, label) = if fused {
            let slot = &mut self.fused_pipelines[evaluation.index()];
            let pipeline = if let Some(compiler) = compiler {
                let module = self.module.clone();
                let layout = self.pipeline_layout.clone();
                let Some(pipeline) = slot.get(compiler, "ambient occlusion", || {
                    move |creator: &Creator<'_>| {
                        Self::make_fused(creator, &module, &layout, evaluation)
                    }
                }) else {
                    return;
                };
                &*pipeline
            } else {
                slot.ready().expect("test temporal pipeline compiled")
            };
            (
                pipeline,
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
                (9, wgpu::BindingResource::Sampler(&self.point_sampler)),
                super::texture_entry(10, normals),
            ],
        );
        let workgroups = if fused {
            [size[0].div_ceil(16), size[1].div_ceil(8)]
        } else {
            size.map(|s| s.div_ceil(8))
        };
        super::dispatch(pass, pipeline, group, workgroups);
    }
}
