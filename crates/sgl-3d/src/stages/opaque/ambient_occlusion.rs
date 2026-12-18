//! Current-frame XeGTAO visibility and bent normals. See ambient_occlusion/README.md.
mod temporal;
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::{
    settings::AmbientOcclusionQuality, shading::uniforms::ViewUniform,
    view::cached_group::CachedGroup,
};
#[cfg(test)]
pub(crate) use temporal::TEMPORAL_MODULE;

/// XeGTAO's pure kernels, which ambient occlusion and screen-space
/// indirect light both take.
pub(crate) static XE_GTAO_KERNELS: crate::shading::Module = crate::shading::Module {
    name: "xegtao_kernels",
    source: sgl_post_fx::embed_wgsl!("xegtao_kernels.wgsl"),
    deps: &[],
};
/// Shared packed working-word layout and bilateral denoise kernel for ambient
/// occlusion's main, standalone denoise, and fused temporal passes.
static AO_WORKING: crate::shading::Module = crate::shading::Module {
    name: "ao_working",
    source: sgl_post_fx::embed_wgsl!("ambient_occlusion/working.wgsl"),
    deps: &[&XE_GTAO_KERNELS],
};
/// XeGTAO's passes.
pub(crate) static XE_GTAO: crate::shading::Module = crate::shading::Module {
    name: "ambient_occlusion",
    source: sgl_post_fx::embed_wgsl!("ambient_occlusion.wgsl"),
    deps: &[&crate::shading::GBUFFER, &XE_GTAO_KERNELS, &AO_WORKING],
};
/// The entry points XeGTAO's pipelines are created with.
pub(crate) const PREFILTER_ENTRY: &str = "prefilter_depths";
pub(crate) const PREFILTER_MIP4_ENTRY: &str = "prefilter_depth4";
pub(crate) const MAIN_PASS_ENTRY: &str = "main_pass";
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DENOISE_ENTRY: &str = "denoise";

/// Evaluation layout for `main_pass` and fused `temporal::resolve_from_working`:
/// one owner shared by target allocation, pipeline specialization, dispatch,
/// and temporal reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Evaluation {
    /// Low quality at >= 16x16: one visible receiver per 2x2 block in
    /// `ceil(W/2) x ceil(H/2)` targets, reconstructed bilaterally in `temporal`.
    Half = 0,
    /// Medium/High/Ultra at >= 16x16: lockstep half-width alternating-parity
    /// checkerboard pairs in `ceil(W/2) x H` targets.
    Checkerboard = 1,
    /// Tiny (< 16px on either axis): full-rate with bounded integer mip loads.
    Tiny = 2,
}

impl Evaluation {
    fn of(size: [u32; 2], quality: AmbientOcclusionQuality) -> Self {
        if size[0] < 16 || size[1] < 16 {
            Self::Tiny
        } else if quality == AmbientOcclusionQuality::Low {
            Self::Half
        } else {
            Self::Checkerboard
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    fn working_size(self, size: [u32; 2]) -> [u32; 2] {
        match self {
            Self::Half => [size[0].div_ceil(2), size[1].div_ceil(2)],
            Self::Checkerboard => [size[0].div_ceil(2), size[1]],
            Self::Tiny => size,
        }
    }

    fn workgroups(self, size: [u32; 2]) -> [u32; 2] {
        match self {
            Self::Half => [size[0].div_ceil(16), size[1].div_ceil(16)],
            Self::Checkerboard => [size[0].div_ceil(16), size[1].div_ceil(8)],
            Self::Tiny => [size[0].div_ceil(8), size[1].div_ceil(8)],
        }
    }
}

/// The least search radius in metres: the low end of XeGTAO's expected
/// range (`XeGTAO.h` `GTAOImGuiSettings`) and of Godot's
/// `Environment::ssao_radius` (b130438 `scene/resources/environment.cpp`).
/// The pass divides by the radius, so zero has no defined visibility.
const MIN_RADIUS: f32 = 0.01;
/// The greatest search radius in metres, to which XeGTAO's
/// `GTAOImGuiSettings` clamps it.
const MAX_RADIUS: f32 = 10000.;

fn effective_radius(radius: f32) -> f32 {
    if radius.is_nan() {
        MIN_RADIUS
    } else {
        radius.clamp(MIN_RADIUS, MAX_RADIUS)
    }
}

/// The most slices and steps a pixel takes: XeGTAO's Ultra preset
/// (`MOST_SLICES` and `MOST_STEPS` in ambient_occlusion.wgsl).
const MOST_SLICES: u32 = 9;
const MOST_STEPS: u32 = 3;
/// The working depth's mips: XeGTAO_PrefilterDepths16x16's five.
const DEPTH_MIPS: usize = 5;
/// The working depth pyramid's format: upstream's `R16Float`, where the
/// device stores to it (`graphics_device::features`), else core WebGPU's
/// `R32Float` (`XE_GTAO_FP32_DEPTHS`). The depths are clamped to the
/// largest half float either way.
fn depth_format(device: &wgpu::Device) -> wgpu::TextureFormat {
    if device
        .features()
        .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    {
        wgpu::TextureFormat::R16Float
    } else {
        wgpu::TextureFormat::R32Float
    }
}
/// The scale that lifts a pixel off its own stored depth (`DEPTH_BIAS` in
/// ambient_occlusion.wgsl): XeGTAO.hlsli 279-284's for each depth format.
/// The FP32 scale is under half a step of a half float, whose rounding it
/// would leave as self-occlusion.
fn depth_bias(depth_format: wgpu::TextureFormat) -> f64 {
    if depth_format == wgpu::TextureFormat::R16Float {
        0.9992
    } else {
        0.99999
    }
}
/// The Hilbert curve's tile, texels across (`XE_HILBERT_WIDTH`), over which
/// the main pass's noise repeats.
pub(crate) const HILBERT_WIDTH: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view: [[f32; 4]; 4],
    size: [u32; 2],
    pixel_size: [f32; 2],
    depth_unpack: [f32; 2],
    ndc_mul: [f32; 2],
    ndc_add: [f32; 2],
    radius: f32,
    slices: u32,
    steps: u32,
    noise_index: u32,
    padding: [u32; 2],
}
/// The working depth's pyramid, which ambient occlusion and screen-space
/// indirect light both read.
struct Pyramid {
    size: [u32; 2],
    depth: wgpu::TextureView,
    mips: [wgpu::TextureView; DEPTH_MIPS],
}
/// Ambient occlusion's own targets.
struct Targets {
    size: [u32; 2],
    /// The evaluation layout (`working` and `bent` dimensions).
    evaluation: Evaluation,
    working: wgpu::TextureView,
    /// `main_pass`'s world-space bent normals beside `working`
    /// (`pack_bent` in working.wgsl).
    bent: wgpu::TextureView,
    #[cfg(all(test, not(target_arch = "wasm32")))]
    output: wgpu::TextureView,
}
#[cfg(all(test, not(target_arch = "wasm32")))]
const PASS_GROUPS: usize = 4;
#[cfg(not(all(test, not(target_arch = "wasm32"))))]
const PASS_GROUPS: usize = 3;
pub(crate) struct AmbientOcclusion {
    prefilter: wgpu::ComputePipeline,
    prefilter_mip4: wgpu::ComputePipeline,
    module: wgpu::ShaderModule,
    /// The pyramid's format, which `module` stores to (`depth_format`).
    depth_format: wgpu::TextureFormat,
    main_pipeline_layout: wgpu::PipelineLayout,
    /// Specialized `main_pass` pipelines sharing `groups[2]`'s explicit
    /// layout, indexed by `Evaluation`:
    /// `[0]` half-resolution 2x2 blocks with hardware sampler (Low, >= 16px),
    /// `[1]` lockstep checkerboard with packed pairs (Medium/High/Ultra, >= 16px),
    /// `[2]` full-rate with bounded integer mip loads (tiny < 16px targets).
    /// Unused variants compile lazily on first use.
    main: [Compiled<wgpu::ComputePipeline>; 3],
    #[cfg(all(test, not(target_arch = "wasm32")))]
    denoise: wgpu::ComputePipeline,
    #[cfg(all(test, not(target_arch = "wasm32")))]
    denoise_checker: wgpu::ComputePipeline,
    /// One group per pass, retaining its layout and bound identities.
    groups: [CachedGroup; PASS_GROUPS],
    /// `point_sampler`, for the depth pyramid's reads.
    point_sampler: wgpu::Sampler,
    /// The prefilter's parameters, apart from the main pass's.
    pyramid_params: wgpu::Buffer,
    params: wgpu::Buffer,
    hilbert_lut: wgpu::TextureView,
    pyramid: Option<Pyramid>,
    targets: Option<Targets>,
    temporal: temporal::Temporal,
}
impl AmbientOcclusion {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub(crate) fn forget_inputs(&mut self) {
        self.groups.iter_mut().for_each(CachedGroup::forget);
        self.temporal.forget_inputs();
    }

    /// Releases private render-size targets, history, and cached bind groups
    /// once a frame with ambient occlusion disabled commits (`F-4`, `AR-14`),
    /// keeping compiled pipelines warm.
    pub(crate) fn release_targets(&mut self) {
        self.pyramid = None;
        self.targets = None;
        self.groups.iter_mut().for_each(CachedGroup::forget);
        self.temporal.release_targets();
    }

    /// The denoise (or half-res bilateral reconstruction) and accumulation of
    /// the visibility `encode_visibility` left, into the frame's `pass`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        compiler: &Compiler,
        pass: &mut wgpu::ComputePass<'_>,
        depth: &wgpu::TextureView,
        normals: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: crate::view::history::HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
    ) {
        let targets = self.targets.as_ref().unwrap();
        self.temporal.encode_from_working(
            device,
            queue,
            compiler,
            pass,
            &targets.working,
            &targets.bent,
            depth,
            normals,
            motion,
            history,
            quality,
            radius,
        );
    }
    /// Settles the last render's accumulation: see `Kept::settle`.
    pub(crate) fn settle(&mut self, finished: bool) {
        self.temporal.settle(finished);
    }
    /// The visibility the last resolved frame accumulated.
    pub(crate) fn output(&self) -> Option<&wgpu::TextureView> {
        self.temporal.output()
    }
    /// The bytes the stage's own targets take a render pixel, apart from the
    /// depth pyramid and the test-only denoised target: XeGTAO's working
    /// words, its bent normals and the accumulation's history pair, each
    /// target's whole texels over the render size's pixels.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn bytes_per_pixel(&self) -> Option<f64> {
        let targets = self.targets.as_ref()?;
        let bytes = |view: &wgpu::TextureView| {
            let texture = view.texture();
            let texel = texture.format().block_copy_size(None)?;
            Some(u64::from(texture.width()) * u64::from(texture.height()) * u64::from(texel))
        };
        let pixels = u64::from(targets.size[0]) * u64::from(targets.size[1]);
        let own = bytes(&targets.working)? + bytes(&targets.bent)?;
        Some((own + self.temporal.bytes()?) as f64 / pixels as f64)
    }
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn raw(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.working)
    }
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn depth_pyramid(&self) -> Option<&wgpu::Texture> {
        self.pyramid.as_ref().map(|p| p.depth.texture())
    }

    fn make_main(
        creator: &Creator<'_>,
        module: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        depth_format: wgpu::TextureFormat,
        evaluation: Evaluation,
    ) -> Creation<wgpu::ComputePipeline> {
        let (label, use_sampler, half_res, checkerboard) = match evaluation {
            Evaluation::Half => ("main_pass (half)", true, true, false),
            Evaluation::Checkerboard => ("main_pass (checkerboard)", true, false, true),
            Evaluation::Tiny => ("main_pass (tiny)", false, false, false),
        };
        let constants = [
            ("USE_SAMPLER", f64::from(u8::from(use_sampler))),
            ("HALF_RES", f64::from(u8::from(half_res))),
            ("CHECKERBOARD", f64::from(u8::from(checkerboard))),
            ("DEPTH_BIAS", depth_bias(depth_format)),
        ];
        creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module,
            entry_point: Some(MAIN_PASS_ENTRY),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                zero_initialize_workgroup_memory: true,
            },
            cache: None,
        })
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn new(creator: &Creator<'_>, queue: &wgpu::Queue) -> Creation<Self> {
        Self::new_for(creator, queue, None)
    }

    /// Creates AO pipelines; when `initial` is provided, only the active
    /// `main_pass` and temporal variant are compiled upfront and inactive
    /// variants compile lazily if quality or tiny-target status changes.
    pub(crate) fn new_for(
        creator: &Creator<'_>,
        queue: &wgpu::Queue,
        initial: Option<([u32; 2], AmbientOcclusionQuality)>,
    ) -> Creation<Self> {
        let device = creator.device();
        let depth_format = depth_format(device);
        // WGSL names a storage texture's format in its type, so the module
        // is composed for the pyramid's; only the pyramid is `r32float`.
        let mut source = crate::shading::compose(&[&XE_GTAO]);
        if depth_format == wgpu::TextureFormat::R16Float {
            source = source.replace("<r32float, write>", "<r16float, write>");
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("XeGTAO"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let main_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("XeGTAO main pass layout"),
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
                        binding: 2,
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
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 11,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 12,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 13,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let main_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("XeGTAO main pass pipeline layout"),
            bind_group_layouts: &[Some(&main_bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = |name| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines =
            Creation::array([pipeline(PREFILTER_ENTRY), pipeline(PREFILTER_MIP4_ENTRY)]);
        let initial_evaluation = initial.map(|(size, quality)| Evaluation::of(size, quality));
        let main_pipelines: Creation<[Compiled<wgpu::ComputePipeline>; 3]> =
            match initial_evaluation {
                Some(evaluation) => Self::make_main(
                    creator,
                    &module,
                    &main_pipeline_layout,
                    depth_format,
                    evaluation,
                )
                .map(move |pipe| {
                    let mut slots = [
                        Compiled::default(),
                        Compiled::default(),
                        Compiled::default(),
                    ];
                    slots[evaluation.index()] = Compiled::from(pipe);
                    slots
                }),
                None => Creation::array([
                    Self::make_main(
                        creator,
                        &module,
                        &main_pipeline_layout,
                        depth_format,
                        Evaluation::Half,
                    ),
                    Self::make_main(
                        creator,
                        &module,
                        &main_pipeline_layout,
                        depth_format,
                        Evaluation::Checkerboard,
                    ),
                    Self::make_main(
                        creator,
                        &module,
                        &main_pipeline_layout,
                        depth_format,
                        Evaluation::Tiny,
                    ),
                ])
                .map(|[a, b, c]| [Compiled::from(a), Compiled::from(b), Compiled::from(c)]),
            };
        let point_sampler = point_sampler(device);
        let temporal =
            temporal::Temporal::new_for(creator, point_sampler.clone(), initial_evaluation);
        let pyramid_params = params_buffer(device, "XeGTAO depth prefilter constants");
        let params = params_buffer(device, "XeGTAO constants");
        let hilbert_lut = hilbert_lut(device, queue);
        #[cfg(all(test, not(target_arch = "wasm32")))]
        {
            let denoise_bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("XeGTAO denoise layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: wgpu::BufferSize::new(
                                    std::mem::size_of::<Params>() as u64,
                                ),
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::R32Uint,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 6,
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
            let denoise_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("XeGTAO denoise pipeline layout"),
                    bind_group_layouts: &[Some(&denoise_bind_group_layout)],
                    immediate_size: 0,
                });
            let denoise_pipeline = |label, checkerboard: bool| {
                let constants = [("CHECKERBOARD", f64::from(u8::from(checkerboard)))];
                creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&denoise_pipeline_layout),
                    module: &module,
                    entry_point: Some(DENOISE_ENTRY),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        zero_initialize_workgroup_memory: true,
                    },
                    cache: None,
                })
            };
            let denoise_pipelines = Creation::array([
                denoise_pipeline("denoise (full)", false),
                denoise_pipeline("denoise (checkerboard)", true),
            ]);
            pipelines
                .zip(main_pipelines)
                .zip(denoise_pipelines)
                .zip(temporal)
                .map(
                    move |(
                        (([prefilter, prefilter_mip4], main), [denoise, denoise_checker]),
                        temporal,
                    )| {
                        let groups = [
                            CachedGroup::new(prefilter.get_bind_group_layout(0)),
                            CachedGroup::new(prefilter_mip4.get_bind_group_layout(0)),
                            CachedGroup::new(main_bind_group_layout),
                            CachedGroup::new(denoise_bind_group_layout),
                        ];
                        Self {
                            prefilter,
                            prefilter_mip4,
                            module,
                            depth_format,
                            main_pipeline_layout,
                            main,
                            denoise,
                            denoise_checker,
                            groups,
                            point_sampler,
                            pyramid_params,
                            params,
                            hilbert_lut,
                            pyramid: None,
                            targets: None,
                            temporal,
                        }
                    },
                )
        }
        #[cfg(not(all(test, not(target_arch = "wasm32"))))]
        {
            pipelines.zip(main_pipelines).zip(temporal).map(
                move |(([prefilter, prefilter_mip4], main), temporal)| {
                    let groups = [
                        CachedGroup::new(prefilter.get_bind_group_layout(0)),
                        CachedGroup::new(prefilter_mip4.get_bind_group_layout(0)),
                        CachedGroup::new(main_bind_group_layout),
                    ];
                    Self {
                        prefilter,
                        prefilter_mip4,
                        module,
                        depth_format,
                        main_pipeline_layout,
                        main,
                        groups,
                        point_sampler,
                        pyramid_params,
                        params,
                        hilbert_lut,
                        pyramid: None,
                        targets: None,
                        temporal,
                    }
                },
            )
        }
    }
    /// The depth pyramid and visibility of a frame, as the opaque stage
    /// encodes them in turn (`encode_depth_pyramid`, `encode_visibility`),
    /// and the standalone denoise, in one pass.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        normals: &wgpu::TextureView,
        view: &ViewUniform,
        quality: AmbientOcclusionQuality,
        radius: f32,
        noise_index: u32,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        let mut pass = pass(encoder, timing);
        self.encode_depth_pyramid(device, queue, &mut pass, depth, view, radius);
        self.encode_visibility(
            device,
            queue,
            None,
            &mut pass,
            normals,
            view,
            quality,
            radius,
            noise_index,
        );
        let targets = self.targets.as_ref().unwrap();
        if targets.evaluation != Evaluation::Half {
            let denoise = if targets.evaluation == Evaluation::Checkerboard {
                &self.denoise_checker
            } else {
                &self.denoise
            };
            encode_denoise(
                denoise,
                &self.params,
                &mut self.groups[3],
                device,
                &mut pass,
                &targets.working,
                &targets.output,
                targets.size,
            );
        }
        &targets.output
    }

    /// XeGTAO_PrefilterDepths16x16 over `depth`, seen by `view`, its mips
    /// filtered for a search of `radius` metres, into the frame's `pass`.
    pub(crate) fn encode_depth_pyramid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::ComputePass<'_>,
        depth: &wgpu::TextureView,
        view: &ViewUniform,
        radius: f32,
    ) {
        let size = [depth.texture().width(), depth.texture().height()];
        if self.pyramid.as_ref().is_none_or(|p| p.size != size) {
            self.pyramid = Some(Pyramid::new(device, size, self.depth_format));
        }
        let params = params(size, view, AmbientOcclusionQuality::Off, radius, 0);
        crate::counters::write_buffer(queue, &self.pyramid_params, 0, bytemuck::bytes_of(&params));
        let pyramid = self.pyramid.as_ref().unwrap();
        let group = self.groups[0].get(
            device,
            "XeGTAO depth mips 0-3",
            &[
                (0, self.pyramid_params.as_entire_binding()),
                texture_entry(1, depth),
                texture_entry(3, &pyramid.mips[0]),
                texture_entry(7, &pyramid.mips[1]),
                texture_entry(8, &pyramid.mips[2]),
                texture_entry(9, &pyramid.mips[3]),
            ],
        );
        // An 8x8 group filters a 16x16 tile.
        dispatch(
            pass,
            &self.prefilter,
            group,
            [size[0].div_ceil(16), size[1].div_ceil(16)],
        );
        let group = self.groups[1].get(
            device,
            "XeGTAO depth mip 4",
            &[
                (0, self.pyramid_params.as_entire_binding()),
                texture_entry(2, &pyramid.mips[3]),
                texture_entry(10, &pyramid.mips[4]),
            ],
        );
        dispatch(
            pass,
            &self.prefilter_mip4,
            group,
            size.map(|extent| (extent >> (DEPTH_MIPS - 1)).max(1).div_ceil(8)),
        );
    }

    /// XeGTAO's horizon integration over the depth pyramid this frame built
    /// (`encode_depth_pyramid`, at the same `radius`) and `normals`, seen by
    /// `view`, with its world-space bent normals (D-186). Into the frame's
    /// `pass`, after the pyramid's dispatches.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_visibility(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        compiler: Option<&Compiler>,
        pass: &mut wgpu::ComputePass<'_>,
        normals: &wgpu::TextureView,
        view: &ViewUniform,
        quality: AmbientOcclusionQuality,
        radius: f32,
        noise_index: u32,
    ) -> &wgpu::TextureView {
        let pyramid = self
            .pyramid
            .as_ref()
            .expect("the frame built the depth pyramid");
        let size = pyramid.size;
        let evaluation = Evaluation::of(size, quality);
        if self
            .targets
            .as_ref()
            .is_none_or(|targets| (targets.size, targets.evaluation) != (size, evaluation))
        {
            self.targets = Some(Targets::new(device, size, evaluation));
        }
        let targets = self.targets.as_ref().unwrap();
        let params = params(size, view, quality, radius, noise_index);
        crate::counters::write_buffer(queue, &self.params, 0, bytemuck::bytes_of(&params));
        let group = self.groups[2].get(
            device,
            "XeGTAO horizon integration",
            &[
                (0, self.params.as_entire_binding()),
                texture_entry(2, &pyramid.depth),
                texture_entry(4, normals),
                texture_entry(5, &targets.working),
                texture_entry(11, &self.hilbert_lut),
                (12, wgpu::BindingResource::Sampler(&self.point_sampler)),
                texture_entry(13, &targets.bent),
            ],
        );
        let pipeline = if let Some(compiler) = compiler {
            let module = self.module.clone();
            let layout = self.main_pipeline_layout.clone();
            let depth_format = self.depth_format;
            let Some(pipeline) =
                self.main[evaluation.index()].get(compiler, "ambient occlusion", || {
                    move |creator: &Creator<'_>| {
                        Self::make_main(creator, &module, &layout, depth_format, evaluation)
                    }
                })
            else {
                return &targets.working;
            };
            &*pipeline
        } else {
            self.main[evaluation.index()]
                .ready()
                .expect("test main_pass pipeline compiled")
        };
        dispatch(pass, pipeline, group, evaluation.workgroups(size));
        &targets.working
    }
}
/// The stage's non-filtering point/clamp sampler, which the main pass reads
/// the depth pyramid through and the temporal pass gathers its history with.
fn point_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("XeGTAO point sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    })
}
/// A uniform buffer holding one `Params`.
fn params_buffer(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}
/// View-ray reconstruction constants `(ndc_mul, ndc_add)` undoing `jitter` and
/// lens shift from `projection` (shared by `main_pass` and half-res temporal
/// plane-distance bilateral weights, `AR-2`).
pub(super) fn ray_reconstruction(
    projection: [[f32; 4]; 4],
    jitter: [f32; 2],
) -> ([f32; 2], [f32; 2]) {
    let tan_half = [1.0 / projection[0][0], 1.0 / projection[1][1]];
    let ndc_mul = [2.0 * tan_half[0], -2.0 * tan_half[1]];
    // Depth and normals rasterize with the view's subpixel offset.
    // Undo that offset before reconstructing their view-space rays,
    // as a full inverse projection does (also post-fx's DFX-15).
    // ViewUniform::jitter stores half the NDC translation.
    let ndc_add = [
        -tan_half[0] * (1.0 + 2.0 * jitter[0] - projection[2][0]),
        tan_half[1] * (1.0 - 2.0 * jitter[1] + projection[2][1]),
    ];
    (ndc_mul, ndc_add)
}

/// The passes' parameters for a frame of `size` seen by `view`, at
/// `quality`, with a search radius of `radius` metres, clamped to the radii
/// XeGTAO takes.
fn params(
    size: [u32; 2],
    view: &ViewUniform,
    quality: AmbientOcclusionQuality,
    radius: f32,
    noise_index: u32,
) -> Params {
    let (slices, steps) = match quality {
        AmbientOcclusionQuality::Off | AmbientOcclusionQuality::Low => (1, 2),
        AmbientOcclusionQuality::Medium => (2, 2),
        AmbientOcclusionQuality::High => (3, 3),
        AmbientOcclusionQuality::Ultra => (MOST_SLICES, MOST_STEPS),
        AmbientOcclusionQuality::Preset => {
            unreachable!("AmbientOcclusionQuality::Preset must be resolved before dispatch")
        }
    };
    let projection = view.projection;
    let mul = -projection[3][2];
    let mut add = projection[2][2];
    if mul * add < 0.0 {
        add = -add;
    }
    let (ndc_mul, ndc_add) = ray_reconstruction(projection, view.jitter);
    Params {
        view: view.view,
        size,
        pixel_size: [1.0 / size[0] as f32, 1.0 / size[1] as f32],
        depth_unpack: [mul, add],
        ndc_mul,
        ndc_add,
        radius: effective_radius(radius),
        slices,
        steps,
        noise_index,
        padding: [0; 2],
    }
}
/// XeGTAO_Denoise's final pass from `working` into `output`, both
/// `size`, with the parameters the frame's `encode` wrote.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
fn encode_denoise(
    pipeline: &wgpu::ComputePipeline,
    params: &wgpu::Buffer,
    group: &mut CachedGroup,
    device: &wgpu::Device,
    pass: &mut wgpu::ComputePass<'_>,
    working: &wgpu::TextureView,
    output: &wgpu::TextureView,
    size: [u32; 2],
) {
    let group = group.get(
        device,
        "XeGTAO spatial denoise",
        &[
            (0, params.as_entire_binding()),
            texture_entry(5, output),
            texture_entry(6, working),
        ],
    );
    // Each invocation denoises two horizontally adjacent pixels.
    dispatch(
        pass,
        pipeline,
        group,
        [size[0].div_ceil(16), size[1].div_ceil(8)],
    );
}
/// `XeGTAO.h` `HilbertIndex`: the cell's place along the Hilbert curve
/// through the tile.
fn hilbert_index(mut x: u32, mut y: u32) -> u32 {
    let mut index = 0;
    let mut level = HILBERT_WIDTH / 2;
    while level > 0 {
        let region_x = u32::from(x & level > 0);
        let region_y = u32::from(y & level > 0);
        index += level * level * ((3 * region_x) ^ region_y);
        if region_y == 0 {
            if region_x == 1 {
                x = HILBERT_WIDTH - 1 - x;
                y = HILBERT_WIDTH - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        level /= 2;
    }
    index
}
/// The main pass's noise takes each pixel's Hilbert index from this R16Uint
/// table of `hilbert_index`, row-major, as vaGTAO's
/// `XE_GTAO_HILBERT_LUT_AVAILABLE` path does.
fn hilbert_lut(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let indices: Vec<u16> = (0..HILBERT_WIDTH * HILBERT_WIDTH)
        .map(|cell| hilbert_index(cell % HILBERT_WIDTH, cell / HILBERT_WIDTH) as u16)
        .collect();
    crate::counters::texture_init(
        device,
        queue,
        &wgpu::TextureDescriptor {
            label: Some("XeGTAO Hilbert indices"),
            size: wgpu::Extent3d {
                width: HILBERT_WIDTH,
                height: HILBERT_WIDTH,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&indices),
    )
    .create_view(&Default::default())
}
fn texture_entry(binding: u32, view: &wgpu::TextureView) -> (u32, wgpu::BindingResource<'_>) {
    (binding, wgpu::BindingResource::TextureView(view))
}
/// The one pass a frame's ambient occlusion takes, in its timing group:
/// the depth pyramid's dispatches, the horizon integration's and the
/// accumulation's, each reading what the one before wrote (D-184).
pub(crate) fn pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    timing: Option<&crate::timing::GpuTiming>,
) -> wgpu::ComputePass<'a> {
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("XeGTAO"),
        timestamp_writes: timing.and_then(|t| t.compute_pass("ambient occlusion")),
    })
}
fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    workgroups: [u32; 2],
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(workgroups[0], workgroups[1], 1);
}
fn make_texture(
    device: &wgpu::Device,
    label: &str,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
    mip_level_count: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: extent[0],
            height: extent[1],
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
impl Pyramid {
    fn new(device: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat) -> Self {
        let depth = make_texture(
            device,
            "XeGTAO depth pyramid",
            [size[0].max(16), size[1].max(16)],
            format,
            DEPTH_MIPS as u32,
        );
        let mips = std::array::from_fn(|mip| {
            depth.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: mip as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });
        Self {
            size,
            depth: depth.create_view(&Default::default()),
            mips,
        }
    }
}
impl Targets {
    /// The targets of a frame of `size`, sized for `evaluation`:
    /// `ceil(W/2) x ceil(H/2)` for `Half`, `ceil(W/2) x H` for `Checkerboard`,
    /// and full `size` for `Tiny`.
    fn new(device: &wgpu::Device, size: [u32; 2], evaluation: Evaluation) -> Self {
        let make = |label, extent| {
            make_texture(device, label, extent, wgpu::TextureFormat::R32Uint, 1)
                .create_view(&Default::default())
        };
        let working = evaluation.working_size(size);
        Self {
            size,
            evaluation,
            working: make("XeGTAO packed working visibility", working),
            bent: make("XeGTAO working bent normals", working),
            #[cfg(all(test, not(target_arch = "wasm32")))]
            output: make("XeGTAO visibility", size),
        }
    }
}

/// The constants with WGSL twins.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 3] {
    [
        ("MOST_SLICES", MOST_SLICES),
        ("MOST_STEPS", MOST_STEPS),
        ("HILBERT_WIDTH", HILBERT_WIDTH),
    ]
    .map(|(name, value)| {
        crate::shading::layout_tests::Constant::new(
            "ambient_occlusion",
            name,
            naga::Literal::U32(value),
        )
    })
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 1] {
    [crate::shading::layout_tests::mirror!(
        "ambient_occlusion",
        "Params",
        Params,
        [
            view,
            size,
            pixel_size,
            depth_unpack,
            ndc_mul,
            ndc_add,
            radius,
            slices,
            steps,
            noise_index,
        ]
    )]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod integration_tests;
