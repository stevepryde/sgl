//! World-space reflection rays, direct or for screen-space misses, on moving objects or
//! everything, and their denoiser, as Wicked Engine's RT reflections run them
//! (`Postprocess_RTReflection`, wiRenderer.cpp): trace at half resolution,
//! spatial resolve, temporal accumulation, bilateral upsample; the tracing
//! pixels that need a ray classified first and traced from a list, as
//! FidelityFX SSSR traces its rays (`classify`).
use crate::settings::WorldSpaceReflections;
use crate::shading;
use crate::view::cached_group::{CachedGroup, joined};
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::compute_groups::ComputeGroups;
use crate::view::frame::HardwareRays;
use crate::view::history::{HistoryFrame, Kept, StageRun};
use crate::view::pipelines::{LitConstants, PipelineSpecialisations};
use crate::view::reflection_camera;
use crate::view::trace_paths::{TracePaths, TracePipelines, TraceProgram};
use std::collections::HashMap;

pub(crate) mod classify;

/// Wicked's default RT reflection downscale.
const DOWNSCALE: u32 = 2;
/// Hybrid ray limit and escaped-sky reprojection distance, in metres: Wicked's default RT
/// reflection range (4323a33 `Postprocess_RTReflection`,
/// wiRenderer.h).
const RANGE: f32 = 1000.;

pub(crate) struct Inputs<'a> {
    /// The opaque depth, and the surface depth nearer than it under a
    /// receiver, whose pixels the rays skip, keep no history at and leave
    /// out of the upsample's blur.
    pub depth: &'a wgpu::TextureView,
    pub surface_depth: &'a wgpu::TextureView,
    pub normal: &'a wgpu::TextureView,
    pub material: &'a wgpu::TextureView,
    pub f0: &'a wgpu::TextureView,
    pub anisotropy: &'a wgpu::TextureView,
    pub motion: &'a wgpu::TextureView,
    pub source_id: &'a wgpu::TextureView,
    pub screen_space: &'a wgpu::TextureView,
    /// World rays supply the traced lobe directly, without a screen trace.
    pub direct: bool,
    pub camera: reflection_camera::Camera,
    /// Alpha roughness below which screen-space reflections trace a lobe,
    /// and the width of their fade below that in perceptual roughness.
    pub traced: f32,
    pub fade: f32,
}

/// `WorldParams` in world_reflections_common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inverse_view_projection: [[f32; 4]; 4],
    reprojection: [[f32; 4]; 4],
    eye: [f32; 4],
    full: [f32; 4],
    reduced: [f32; 4],
    frame: u32,
    rays: u32,
    traced: f32,
    range: f32,
    previous_near: f32,
    fade: f32,
    jitter_delta: [f32; 2],
    jitter: [u32; 2],
    ray_sequence: [u32; 2],
    resolve_sequence: [u32; 2],
    half: u32,
    direct: u32,
}

/// The terms of the stage's spatio-temporal sequence that are the same at
/// every pixel of a frame (world_reflections_common.wgsl's sampler): on
/// frame `frame` of the stage's run, the Sobol point
/// (`view::sequence::sobol2`), which each pixel's Hilbert-curve R2 shift
/// offsets. The jitter
/// takes the frame's point, the rays' lobe the next and the resolve's
/// scatter the seventh after.
#[derive(Clone, Copy)]
struct FrameSequence {
    jitter: [u32; 2],
    ray: [u32; 2],
    resolve: [u32; 2],
}
impl FrameSequence {
    fn new(frame: u32) -> Self {
        // The point's top 24 bits as a fraction below 1, scaled to the
        // block's pixels, as world_random reads it (exact in f32).
        let jitter = crate::view::sequence::sobol2(frame).map(|bits| {
            let fraction = (bits >> 8) as f32 * (1. / 16_777_216.);
            ((fraction * DOWNSCALE as f32).floor() as u32).min(DOWNSCALE - 1)
        });
        Self {
            jitter,
            ray: crate::view::sequence::sobol2(frame.wrapping_add(1)),
            resolve: crate::view::sequence::sobol2(frame.wrapping_add(7)),
        }
    }
}
impl Params {
    /// The stage's parameters for `camera`, whose history `frame` holds, on
    /// frame `count` of the stage's run (0 restarts it), writing history
    /// `half`, over the `full` and `reduced` grids; `rays` is copied in
    /// after the classification.
    fn new(
        camera: &reflection_camera::Camera,
        frame: &HistoryFrame,
        [count, half]: [u32; 2],
        [full, reduced]: [[u32; 2]; 2],
        [traced, fade]: [f32; 2],
    ) -> Self {
        let reprojection = camera.reprojection(frame, count > 0);
        let [w, h] = full.map(|v| v as f32);
        let [rw, rh] = reduced.map(|v| v as f32);
        let eye = camera.camera_position;
        let previous = frame.previous_camera.unwrap_or(frame.camera);
        let jitter_delta = if count > 0 {
            [
                (previous.jitter[0] - frame.camera.jitter[0]) * 0.5,
                (frame.camera.jitter[1] - previous.jitter[1]) * 0.5,
            ]
        } else {
            [0.; 2]
        };
        let sequence = FrameSequence::new(frame.noise(count));
        Self {
            inverse_view_projection: camera.inverse_view_proj,
            reprojection: reprojection.clip,
            eye: [eye[0], eye[1], eye[2], reprojection.near],
            full: [w, h, 1. / w, 1. / h],
            reduced: [rw, rh, 1. / rw, 1. / rh],
            frame: count,
            rays: 0,
            traced,
            range: RANGE,
            previous_near: reprojection.previous_near,
            fade,
            jitter_delta,
            jitter: sequence.jitter,
            ray_sequence: sequence.ray,
            resolve_sequence: sequence.resolve,
            half,
            direct: 0,
        }
    }
}
#[cfg(all(test, not(target_arch = "wasm32")))]
impl Params {
    /// Parameters holding frame `frame`'s sequence terms alone, writing
    /// history half 0, for a test's own parameters to take the rest from.
    fn sequenced(frame: u32) -> Self {
        let sequence = FrameSequence::new(frame);
        Self {
            jitter: sequence.jitter,
            ray_sequence: sequence.ray,
            resolve_sequence: sequence.resolve,
            ..bytemuck::Zeroable::zeroed()
        }
    }
}

/// Where the listed rays' count lies in the parameters, which the trace
/// reads it from.
const PARAMS_RAYS: wgpu::BufferAddress = std::mem::offset_of!(Params, rays) as u64;

struct Targets {
    full: [u32; 2],
    reduced: [u32; 2],
    indirect: wgpu::TextureView,
    direction_pdf: wgpu::TextureView,
    length: wgpu::TextureView,
    resolve: wgpu::TextureView,
    resolve_variance: wgpu::TextureView,
    reprojection: wgpu::TextureView,
    temporal: [wgpu::TextureView; 2],
    temporal_variance: [wgpu::TextureView; 2],
    depth: [wgpu::TextureView; 2],
    output: wgpu::TextureView,
    lists: classify::Lists,
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl Targets {
    fn new(device: &wgpu::Device, full: [u32; 2]) -> Self {
        let reduced = full.map(|v| (v / DOWNSCALE).max(1));
        let storage = wgpu::TextureUsages::STORAGE_BINDING;
        let hdr = crate::shading::gbuffer::COLOR;
        let float = wgpu::TextureFormat::R32Float;
        let half = |label, format, usage| texture(device, label, reduced, format, usage);
        Self {
            full,
            reduced,
            // Read back by the tests, as the ray-traced shadow stage's.
            indirect: half(
                "world reflection radiance",
                hdr,
                storage | wgpu::TextureUsages::COPY_SRC,
            ),
            direction_pdf: half(
                "world reflection direction and pdf",
                hdr,
                storage | wgpu::TextureUsages::COPY_SRC,
            ),
            length: half("world reflection ray length", float, storage),
            resolve: half("world reflection resolve", hdr, storage),
            // One channel, in the narrowest format WebGPU stores without a
            // feature.
            resolve_variance: half("world reflection resolve variance", float, storage),
            reprojection: half("world reflection reprojection depth", float, storage),
            temporal: [0, 1].map(|_| half("world reflection temporal", hdr, storage)),
            temporal_variance: [0, 1]
                .map(|_| half("world reflection temporal variance", hdr, storage)),
            depth: [0, 1].map(|_| half("world reflection depth history", float, storage)),
            // Read back by the tests.
            output: texture(
                device,
                "world reflections",
                full,
                hdr,
                storage | wgpu::TextureUsages::COPY_SRC,
            ),
            lists: classify::Lists::new(device, full, reduced),
        }
    }
}

/// A denoise pass with its group 0, one for each half of the history pair
/// the frame writes, and its receivers at group 3.
struct Denoise {
    pipeline: wgpu::ComputePipeline,
    groups: [CachedGroup; 2],
    receivers: CachedGroup,
}

impl Denoise {
    fn new(pipeline: wgpu::ComputePipeline) -> Self {
        let group = |index| CachedGroup::new(pipeline.get_bind_group_layout(index));
        Self {
            groups: [group(0), group(0)],
            receivers: group(3),
            pipeline,
        }
    }
}

/// The classification's and the denoiser's programs, which compile apart
/// from the trace's.
struct Programs {
    classify: classify::Classify,
    resolve: Denoise,
    temporal: Denoise,
    upsample: Denoise,
}

impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let denoise_shader = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("world-space reflection denoise"),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[&DENOISE]).into()),
            });
        let compute = |entry_point| {
            creator
                .compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: None,
                    module: &denoise_shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
                .map(Denoise::new)
        };
        classify::Classify::new(creator)
            .zip(Creation::array([
                compute(WORLD_RESOLVE_ENTRY),
                compute(WORLD_TEMPORAL_ENTRY),
                compute(WORLD_UPSAMPLE_ENTRY),
            ]))
            .map(|(classify, [resolve, temporal, upsample])| Self {
                classify,
                resolve,
                temporal,
                upsample,
            })
    }
}

/// World-space rays and their denoiser. Owns its pipelines and their groups,
/// its targets (reallocated when the render size changes) and its history,
/// which continues across consecutive valid frames.
pub(crate) struct WorldReflections {
    /// The trace's programs for each path its rays take, with its receivers
    /// at group 3.
    pub(super) paths: TracePaths,
    /// The trace's pipelines for each set of lit constants, whether the
    /// rays reach static geometry (`world_reach_all`) and path, each
    /// created when a frame first needs it, as the geometry pipelines
    /// specialise on the scene's rectangle lights and decals.
    trace: TracePipelines<(LitConstants, bool)>,
    specialisations: PipelineSpecialisations<LitConstants>,
    /// The classification's and the denoiser's programs.
    programs: Compiled<Programs>,
    sampler: wgpu::Sampler,
    params: wgpu::Buffer,
    targets: Targets,
    /// Keep the sampling mode with the history half it produced. An abandoned
    /// switch must neither continue nor overwrite that half.
    history: Kept<(StageRun, RayMode)>,
}

#[derive(PartialEq)]
struct RayMode {
    reach: WorldSpaceReflections,
    hardware: bool,
    direct: bool,
}

pub(crate) static COMMON: shading::Module = shading::Module {
    name: "world_reflections_common",
    source: sgl_post_fx::embed_wgsl!("world/world_reflections_common.wgsl"),
    deps: &[&shading::GBUFFER, &shading::DEPTH, &shading::HASH],
};
/// The direction a ray takes and the density it is drawn with.
pub(crate) static LOBE: shading::Module = shading::Module {
    name: "world_reflections_lobe",
    source: sgl_post_fx::embed_wgsl!("world/world_reflections_lobe.wgsl"),
    deps: &[&COMMON],
};
/// The trace, a compute pass over the classification's ray list: the lit
/// layout at group 0 (the camera's ray-hit group, with the installed
/// probes), the scene at group 1 and its receivers, list and targets at
/// group 3, with the TLAS on the hardware path. Its pipelines compose the
/// ray function set of the path the frame's rays take (`TracePaths`). The
/// denoiser's receivers are at group 3 too, its own bindings at group 0.
pub(crate) static TRACE: shading::Module = shading::Module {
    name: "world_reflections",
    source: sgl_post_fx::embed_wgsl!("world/world_reflections.wgsl"),
    deps: &[
        &shading::SCENE_RAY_COSTS,
        &shading::BIND_LIT,
        &shading::SURFACE_RAY,
        &shading::SHADOW_MASK_NONE,
        &shading::CONTACT_SHADOW_NONE,
        &COMMON,
        &LOBE,
    ],
};
/// The entry point the trace's pipelines are created with.
pub(crate) const OBSERVED_ENTRY: &str = "world_trace_observed";
pub(crate) const WORLD_TRACE_ENTRY: &str = "world_trace";
pub(crate) static DENOISE: shading::Module = shading::Module {
    name: "world_reflections_denoise",
    source: sgl_post_fx::embed_wgsl!("world/world_reflections_denoise.wgsl"),
    deps: &[
        &COMMON,
        &super::TEMPORAL_REPROJECTION,
        &super::REPROJECTION,
        &shading::LUMINANCE,
    ],
};
/// The entry points the denoiser's pipelines are created with.
pub(crate) const WORLD_RESOLVE_ENTRY: &str = "world_resolve";
pub(crate) const WORLD_TEMPORAL_ENTRY: &str = "world_temporal";
pub(crate) const WORLD_UPSAMPLE_ENTRY: &str = "world_upsample";

impl WorldReflections {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.paths.forget_inputs();
        if let Some(programs) = self.programs.ready_mut() {
            programs.classify.forget_inputs();
            for denoise in [
                &mut programs.resolve,
                &mut programs.temporal,
                &mut programs.upsample,
            ] {
                denoise.groups.iter_mut().for_each(CachedGroup::forget);
                denoise.receivers.forget();
            }
        }
    }

    /// `lit` and `scene` are group 0's lit layout and group 1's.
    pub fn new(
        device: &wgpu::Device,
        lit: &shading::bind::LitLayout,
        scene: &wgpu::BindGroupLayout,
        size: [u32; 2],
    ) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let write = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let sampled = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let unfilterable = sampled(wgpu::TextureSampleType::Float { filterable: false });
        let receivers = [
            entry(0, sampled(wgpu::TextureSampleType::Depth)),
            entry(1, unfilterable),
            entry(2, unfilterable),
            entry(
                4,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(6, sampled(wgpu::TextureSampleType::Uint)),
            entry(8, unfilterable),
            entry(9, sampled(wgpu::TextureSampleType::Uint)),
            entry(10, write(crate::shading::gbuffer::COLOR)),
            entry(11, write(crate::shading::gbuffer::COLOR)),
            entry(12, write(wgpu::TextureFormat::R32Float)),
        ];
        Self {
            paths: TracePaths::new(
                "world-space reflection rays",
                &TRACE,
                &receivers,
                lit,
                scene,
            ),
            trace: HashMap::new(),
            specialisations: PipelineSpecialisations::default(),
            programs: Compiled::default(),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            params: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("world-space reflection parameters"),
                    size: std::mem::size_of::<Params>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            targets: Targets::new(device, size),
            history: Kept::default(),
        }
    }

    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }

    /// Premultiplied radiance of what each receiver's traced lobe reflects
    /// (rgb), and the share of its rays that hit it (a).
    pub fn output(&self) -> &wgpu::TextureView {
        &self.targets.output
    }

    /// Makes the trace's pipeline compiled with `lit` for the path
    /// `hardware` takes, its rays reaching static geometry where `all`;
    /// returns the path it took, or none in a planning pass while the
    /// pipeline is missing (`TracePaths::pipeline`).
    fn trace(
        &mut self,
        gpu: (&wgpu::Device, &Compiler),
        lit: LitConstants,
        hardware: Option<HardwareRays<'_>>,
        all: bool,
    ) -> Option<TraceProgram> {
        self.specialisations
            .retain(&mut self.trace, lit, |&((lit, _), _)| lit);
        self.paths.pipeline(
            gpu,
            hardware,
            (&mut self.trace, (lit, all)),
            "world-space reflection rays",
            move |creator: &Creator<'_>, shader, layout, observed| {
                let constants = [
                    lit.constants().as_slice(),
                    &[
                        ("ray_observation_enabled", f64::from(observed)),
                        ("ray_hdr_enabled", f64::from(lit.ray_hdr)),
                        ("world_reach_all", f64::from(u8::from(all))),
                        ("soft_shadows_enabled", 0.0),
                    ],
                ]
                .concat();
                creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("world-space reflection rays"),
                    layout: Some(layout),
                    module: shader,
                    entry_point: Some(if observed {
                        OBSERVED_ENTRY
                    } else {
                        WORLD_TRACE_ENTRY
                    }),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                })
            },
        )
    }

    /// `groups` are the camera's ray-hit lit group 0 (with the installed
    /// probes) and the scene's group 1; `lit_constants`, the scene's
    /// (`LitConstants::of`); `hardware`, the hardware path the frame's rays
    /// take, if any; `reach`, what they reach (`Moving` or `All`).
    /// Asks for the trace's pipeline and the other programs: the form the
    /// rays take, or none in a planning pass while either is missing.
    pub fn programs(
        &mut self,
        gpu: (&wgpu::Device, &Compiler),
        lit_constants: LitConstants,
        hardware: Option<HardwareRays<'_>>,
        reach: WorldSpaceReflections,
    ) -> Option<TraceProgram> {
        let all = reach == WorldSpaceReflections::All;
        // Both are asked for before a planning pass that lacks one leaves
        // the stage out.
        let form = self.trace(gpu, lit_constants, hardware, all);
        let programs = self
            .programs
            .get(gpu.1, "world-space reflections", || Programs::new);
        programs.and(form)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        #[cfg(feature = "diagnostics")] ray_frames: &mut crate::view::ray_observation::RayFrames,
        encoder: &mut wgpu::CommandEncoder,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        [lit, scene]: [&wgpu::BindGroup; 2],
        maps: Option<&wgpu::BindGroup>,
        lit_constants: LitConstants,
        hardware: Option<HardwareRays<'_>>,
        reach: WorldSpaceReflections,
        history: HistoryFrame,
        size: [u32; 2],
        input: Inputs<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let Some(form) = self.programs((device, compiler), lit_constants, hardware, reach) else {
            return;
        };
        let programs = self.programs.ready_mut().expect("asked for above");
        let all = reach == WorldSpaceReflections::All;
        if self.targets.full != size {
            self.targets = Targets::new(device, size);
            self.history.forget();
        }
        // DiligentFX TemporalAntiAliasing::AccumulationBufferInfo::UpdateConstantBuffer
        // and PostFx::prepare: use history only across valid frames. A camera
        // cut makes receiver motion insufficient; history continues from the
        // last finished frame where the stage ran in it (F-4).
        let mode = RayMode {
            reach,
            hardware: hardware.is_some(),
            direct: input.direct,
        };
        let last = self.history.last();
        let run = StageRun::after(
            last.map(|(run, _)| run),
            history.valid && last.is_some_and(|(_, previous)| *previous == mode),
        );
        self.history.leave((run, mode));
        let t = &self.targets;
        crate::counters::write_buffer(
            queue,
            &self.params,
            0,
            bytemuck::bytes_of(&Params {
                direct: u32::from(input.direct),
                ..Params::new(
                    &input.camera,
                    &history,
                    [run.count, run.current as u32],
                    [t.full, t.reduced],
                    [input.traced, input.fade],
                )
            }),
        );
        let current = run.current;
        let history = 1 - current;
        let view = wgpu::BindingResource::TextureView;
        let receivers = [
            (0, view(input.depth)),
            (1, view(input.normal)),
            (2, view(input.material)),
            (3, view(input.f0)),
            (4, self.params.as_entire_binding()),
        ];
        programs.classify.encode(
            device,
            encoder,
            classify::Bindings {
                targets: [&t.indirect, &t.direction_pdf, &t.length],
                lists: &t.lists,
                depth: input.depth,
                material: input.material,
                f0: input.f0,
                params: &self.params,
                screen_space: input.screen_space,
                surface_depth: input.surface_depth,
            },
            timing,
        );
        // The trace reads its ray count as a parameter: it already binds
        // the eight storage buffers a WebGPU stage is sure of (S3D-1), so
        // the count cannot be a ninth, and this copy is what parts the
        // classification's pass from the trace's (D-184).
        encoder.copy_buffer_to_buffer(
            &t.lists.count,
            classify::RAYS_OFFSET,
            &self.params,
            PARAMS_RAYS,
            4,
        );
        let traced: [_; 10] = [
            (0, view(input.depth)),
            (1, view(input.normal)),
            (2, view(input.material)),
            (4, self.params.as_entire_binding()),
            (6, view(input.source_id)),
            (8, view(input.anisotropy)),
            (9, view(&t.lists.rays)),
            (10, view(&t.indirect)),
            (11, view(&t.direction_pdf)),
            (12, view(&t.length)),
        ];
        // The receivers with the surface depth, which the temporal pass
        // and the upsample bind.
        let surface: [_; 6] = joined(
            receivers
                .iter()
                .cloned()
                .chain([(7, view(input.surface_depth))]),
        );
        #[cfg(feature = "diagnostics")]
        if form.observed {
            let groups = (t.reduced[0] * t.reduced[1])
                .div_ceil(classify::TRACE_THREADS)
                .next_multiple_of(classify::GROUP_ROW);
            self.paths
                .prepare_costs(device, ray_frames.pipeline(), 0, groups, 1);
        }
        let trace_group = self.paths.group(device, hardware, &traced);
        // The rays and the denoiser's three dispatches, with no encoder
        // command between them.
        let mut passes = ComputeGroups::new(encoder, timing, "world-space reflections");
        {
            let pass = passes.group("world reflection rays");
            pass.set_pipeline(
                self.trace[&((lit_constants, all), form)]
                    .ready()
                    .expect("the trace's pipeline was made above"),
            );
            pass.set_bind_group(0, lit, &[]);
            pass.set_bind_group(1, scene, &[]);
            if let Some(maps) = maps {
                pass.set_bind_group(2, maps, &[]);
            }
            pass.set_bind_group(3, trace_group, &[]);
            pass.dispatch_workgroups_indirect(&t.lists.count, classify::GROUPS_OFFSET);
        }
        let sampler = || wgpu::BindingResource::Sampler(&self.sampler);
        // `slot`: the half of the history pair a pass that binds it writes;
        // `arguments`: where its indirect arguments lie in the count, a
        // workgroup a listed tile or, for the upsample, four. Each binds the
        // tile list at 60.
        let dispatch = |denoise: &mut Denoise,
                        slot: usize,
                        label: &'static str,
                        entries: &[(u32, wgpu::BindingResource)],
                        receivers: &[(u32, wgpu::BindingResource)],
                        arguments: wgpu::BufferAddress,
                        passes: &mut ComputeGroups<'_>| {
            let bind = denoise.groups[slot].get(device, label, entries);
            let receiver_group =
                denoise
                    .receivers
                    .get(device, "world reflection receivers", receivers);
            let pass = passes.group("world reflection denoise");
            pass.set_pipeline(&denoise.pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.set_bind_group(3, receiver_group, &[]);
            pass.dispatch_workgroups_indirect(&t.lists.count, arguments);
        };
        let tiles = || t.lists.tiles.as_entire_binding();
        dispatch(
            &mut programs.resolve,
            0,
            "world reflection resolve",
            &[
                (10, view(&t.indirect)),
                (11, view(&t.direction_pdf)),
                (12, view(&t.length)),
                (20, view(&t.resolve)),
                (21, view(&t.resolve_variance)),
                (22, view(&t.reprojection)),
                (60, tiles()),
            ],
            &receivers,
            classify::TILE_GROUPS_OFFSET,
            &mut passes,
        );
        dispatch(
            &mut programs.temporal,
            current,
            "world reflection temporal",
            &[
                (8, sampler()),
                (30, view(&t.resolve)),
                (31, view(&t.temporal[history])),
                (32, view(&t.resolve_variance)),
                (33, view(&t.temporal_variance[history])),
                (34, view(&t.reprojection)),
                (35, view(input.motion)),
                (36, view(&t.depth[history])),
                (40, view(&t.temporal[current])),
                (41, view(&t.temporal_variance[current])),
                (42, view(&t.depth[current])),
                (60, tiles()),
            ],
            &surface,
            classify::TILE_GROUPS_OFFSET,
            &mut passes,
        );
        dispatch(
            &mut programs.upsample,
            current,
            "world reflection upsample",
            &[
                (8, sampler()),
                (50, view(&t.temporal[current])),
                (51, view(&t.temporal_variance[current])),
                (52, view(&t.output)),
                (60, tiles()),
            ],
            &surface,
            classify::UPSAMPLE_GROUPS_OFFSET,
            &mut passes,
        );
        drop(passes);
        #[cfg(feature = "diagnostics")]
        if let Some(costs) = self.paths.costs(0) {
            ray_frames.reduce(
                device,
                encoder,
                costs,
                |frame| &mut frame.world,
                |pass| pass.dispatch_workgroups_indirect(&t.lists.count, classify::GROUPS_OFFSET),
            );
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl WorldReflections {
    /// The trace's radiance target, as the last frame left it, with the
    /// share of each tracing pixel's rays that hit in alpha, and the
    /// tracing grid's size.
    pub(crate) fn test_radiance(&self) -> (&wgpu::TextureView, [u32; 2]) {
        (&self.targets.indirect, self.targets.reduced)
    }

    /// The trace's direction target, as the last frame left it: each listed
    /// tracing pixel's ray direction and, in alpha, the density it was
    /// drawn with, 0 where the classification listed no ray.
    pub(crate) fn test_direction_pdf(&self) -> &wgpu::TextureView {
        &self.targets.direction_pdf
    }
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 1] {
    [crate::shading::layout_tests::mirror!(
        "world_reflections",
        "WorldParams",
        Params,
        [
            inverse_view_projection,
            reprojection,
            eye,
            full,
            reduced,
            frame,
            rays,
            traced,
            range,
            previous_near,
            fade,
            jitter_delta,
            jitter,
            ray_sequence,
            resolve_sequence,
            half,
            direct,
        ]
    )]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
