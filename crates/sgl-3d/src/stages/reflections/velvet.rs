//! Godot Engine's screen-space reflections (4.7.2-stable, revision
//! `ed1daf0bf001b61586d9930840f2f1394092c079`, MIT, `LICENSE-godot.txt`), as
//! `SSEffects::screen_space_reflection` (servers/rendering/renderer_rd/effects/
//! ss_effects.cpp) runs them: one mirror ray per pixel through a hierarchical
//! depth buffer, a Gaussian mip chain of the hits, and a resolve that reads
//! each pixel's mip for its roughness and ray length. Nothing is stochastic.
//! SGL3D converts its G-buffer to Godot's inputs first and traces this frame's
//! radiance. TAA's jitter changes those inputs every frame, so SGL3D
//! accumulates the traced hits over frames before the mip chain with Wicked
//! Engine's SSR temporal pass (`godot_reflections_temporal.wgsl`, through the
//! reprojection world-space rays share). The accumulation is the mip chain's
//! first level: each half of the history pair holds the chain in the frame
//! that writes it. The hits' confidence is tone mapped with their radiance
//! (`godot_reflections_tone_map.wgsl`, D-120).
//!
//! SGL3D's orchestration of those passes, in upstream's order: this file
//! encodes them, `targets.rs` allocates what they read and write.
mod targets;

use crate::shading::Module;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Creation, Creator};
use crate::view::compute_groups::ComputeGroups;
use crate::view::history::StageHistory;
use crate::view::reflection_camera;
use glam::{Mat4, Vec4};
use targets::Targets;

static INPUTS: Module = Module {
    name: "godot_reflections_inputs",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_inputs.wgsl"),
    deps: &[&crate::shading::GBUFFER, &crate::shading::PLANAR_COVERAGE],
};
static DOWNSAMPLE: Module = Module {
    name: "godot_reflections_downsample",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_downsample.wgsl"),
    deps: &[&CUTOFF],
};
static HIZ: Module = Module {
    name: "godot_reflections_hiz",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_hiz.wgsl"),
    deps: &[],
};
/// The roughness cutoff shared by selection, trace, temporal filtering and resolve.
static CUTOFF: Module = Module {
    name: "godot_reflections_cutoff",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_cutoff.wgsl"),
    deps: &[],
};
/// The encoding the hits are accumulated, filtered and sampled in, which
/// the trace writes, the filter weighs and the resolve inverts.
static TONE_MAP: Module = Module {
    name: "godot_reflections_tone_map",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_tone_map.wgsl"),
    deps: &[],
};
static TRACE: Module = Module {
    name: "godot_reflections_trace",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_trace.wgsl"),
    deps: &[&super::REPROJECTION, &CUTOFF, &TONE_MAP],
};
static TEMPORAL: Module = Module {
    name: "godot_reflections_temporal",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_temporal.wgsl"),
    deps: &[&super::TEMPORAL_REPROJECTION, &CUTOFF],
};
static FILTER: Module = Module {
    name: "godot_reflections_filter",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_filter.wgsl"),
    deps: &[&TONE_MAP],
};
static RESOLVE: Module = Module {
    name: "godot_reflections_resolve",
    source: sgl_post_fx::embed_wgsl!("velvet/godot_reflections_resolve.wgsl"),
    deps: &[&crate::shading::PRECISION_F32, &TONE_MAP, &CUTOFF],
};
/// The entry points the programs' pipelines are created with: each one's
/// `main`, and the inputs' and the resolve's at half and at full size.
const MAIN_ENTRY: &str = "main";
const INPUTS_HALF_ENTRY: &str = "inputs_half";
const INPUTS_FULL_ENTRY: &str = "inputs_full";
const RESOLVE_HALF_ENTRY: &str = "resolve_half";
const RESOLVE_FULL_ENTRY: &str = "resolve_full";
/// Velvet's programs and the entry points their pipelines are created with.
#[cfg(test)]
pub(crate) static PROGRAMS: [(&Module, &[&str]); 7] = [
    (&INPUTS, &[INPUTS_HALF_ENTRY, INPUTS_FULL_ENTRY]),
    (&DOWNSAMPLE, &[MAIN_ENTRY]),
    (&HIZ, &[MAIN_ENTRY]),
    (&TRACE, &[MAIN_ENTRY]),
    (&TEMPORAL, &[MAIN_ENTRY]),
    (&FILTER, &[MAIN_ENTRY]),
    (&RESOLVE, &[RESOLVE_HALF_ENTRY, RESOLVE_FULL_ENTRY]),
];

/// Godot's `Environment` defaults: `ssr_max_steps`, `ssr_fade_in`,
/// `ssr_fade_out` and `ssr_depth_tolerance` (metres).
const MAX_STEPS: i32 = 64;
const FADE_IN: f32 = 0.15;
const FADE_OUT: f32 = 2.0;
const DEPTH_TOLERANCE: f32 = 0.5;
/// DiligentFX Hydrogent's perceptual limit (f26cfe5, HnPostProcessTask.hpp)
/// with Godot's forward-pass fade width. One mirror ray cannot represent a
/// broad lobe when a bright source leaves the screen. The WGSL twin lives
/// in godot_reflections_cutoff.wgsl.
pub(crate) const ROUGHNESS_CUTOFF: f32 = 0.4;
pub(crate) const ROUGHNESS_FADE: f32 = 0.1;

pub(crate) struct Inputs<'a> {
    /// The surface depth, with the opaque depth and the receiver layer that
    /// select the surface's lobe (the Surface contract).
    pub depth: &'a wgpu::TextureView,
    pub opaque_depth: &'a wgpu::TextureView,
    pub receivers: &'a wgpu::TextureView,
    pub normal: &'a wgpu::TextureView,
    pub material: &'a wgpu::TextureView,
    pub f0: &'a wgpu::TextureView,
    /// The frame's planar coverage mask (`shading::planar_coverage`): a
    /// planar reflector's surface is not traced.
    pub covered: &'a wgpu::TextureView,
    /// This frame's radiance: what the rays reflect.
    pub radiance: &'a wgpu::TextureView,
    /// SGL3D's motion vectors (current minus previous UV) at full resolution.
    pub motion: &'a wgpu::TextureView,
    pub camera: reflection_camera::Camera,
    /// The camera history the accumulation continues across.
    pub frame: crate::view::history::HistoryFrame,
}

/// `ScreenSpaceReflectionSceneData` for one view.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SceneData {
    projection: [[f32; 4]; 4],
    inv_projection: [[f32; 4]; 4],
    reprojection: [[f32; 4]; 4],
    eye_offset: [f32; 4],
}

/// `ScreenSpaceReflectionPushConstant`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TraceParams {
    screen_size: [i32; 2],
    mipmaps: i32,
    num_steps: i32,
    distance_fade: f32,
    curve_fade_in: f32,
    depth_tolerance: f32,
    orthogonal: u32,
}

/// `TemporalParams` in godot_reflections_temporal.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalParams {
    reprojection: [[f32; 4]; 4],
    size: [f32; 4],
    previous_near: f32,
    near: f32,
    flags: u32,
    padding: u32,
    jitter_delta: [f32; 2],
    padding_jitter: [f32; 2],
}
impl TemporalParams {
    /// The temporal pass's parameters at its traced `size` for `camera`,
    /// whose history `frame` holds and the stage `continues` or restarts.
    fn new(
        camera: &reflection_camera::Camera,
        frame: &crate::view::history::HistoryFrame,
        continues: bool,
        size: [u32; 2],
    ) -> Self {
        let reprojection = camera.reprojection(frame, continues);
        let [width, height] = size.map(|v| v as f32);
        let previous = frame.previous_camera.unwrap_or(frame.camera);
        let jitter_delta = if continues {
            [
                (previous.jitter[0] - frame.camera.jitter[0]) * 0.5,
                (frame.camera.jitter[1] - previous.jitter[1]) * 0.5,
            ]
        } else {
            [0.; 2]
        };
        Self {
            reprojection: reprojection.clip,
            size: [width, height, 1. / width, 1. / height],
            previous_near: reprojection.previous_near,
            near: reprojection.near,
            flags: if continues { TEMPORAL_CONTINUES } else { 0 },
            padding: 0,
            jitter_delta,
            padding_jitter: [0.; 2],
        }
    }
}
/// `TemporalParams::flags`: history continues; clear, it resets.
const TEMPORAL_CONTINUES: u32 = 1;

/// `ScreenSpaceReflectionFilterPushConstant`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FilterParams {
    screen_size: [i32; 2],
    mip_level: u32,
    pad: i32,
}

/// The groups of Velvet's passes over one allocation of its targets: one per
/// pass and mip of the two chains, and for the passes that read or write the
/// history, per half of its pair the frame writes.
struct Groups {
    inputs: CachedGroup,
    downsample: CachedGroup,
    /// By mip, from 1.
    hiz: Vec<CachedGroup>,
    trace: CachedGroup,
    /// By the half of the history pair the frame writes.
    temporal: [CachedGroup; 2],
    /// By that half, then by mip, from 1.
    filter: [Vec<CachedGroup>; 2],
    /// By that half.
    resolve: [CachedGroup; 2],
}

/// Velvet: Godot's screen-space reflections with Wicked's temporal
/// accumulation. Owns its pipelines, its targets (reallocated when the
/// render size or half resolution changes) with their groups, and its
/// history, which continues across consecutive valid frames.
pub(crate) struct Velvet {
    inputs_half: wgpu::ComputePipeline,
    inputs_full: wgpu::ComputePipeline,
    downsample: wgpu::ComputePipeline,
    hiz: wgpu::ComputePipeline,
    trace: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    filter: wgpu::ComputePipeline,
    resolve_half: wgpu::ComputePipeline,
    resolve_full: wgpu::ComputePipeline,
    /// Godot's `CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS` without repeat.
    linear: wgpu::Sampler,
    view: wgpu::Buffer,
    scene_data: wgpu::Buffer,
    trace_params: wgpu::Buffer,
    temporal_params: wgpu::Buffer,
    targets: Option<Targets>,
    groups: Option<Groups>,
    /// Frames since history last reset (0 resets it), and the half written,
    /// as the last finished frame left them.
    history: StageHistory,
}

impl Velvet {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        if let Some(targets) = &self.targets {
            self.groups = Some(self.groups(targets));
        }
    }

    pub fn forget_coverage(&mut self) {
        if let Some(groups) = &mut self.groups {
            groups.inputs.forget();
        }
    }

    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let f16 = device.features().contains(wgpu::Features::SHADER_F16);
        let pipeline = |label, program: &'static Module, entry_point| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(
                    crate::shading::compose_precision(&[program], f16).into(),
                ),
            });
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let uniform = |label, size: usize| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        let inputs_half = pipeline("Godot SSR inputs", &INPUTS, INPUTS_HALF_ENTRY);
        let inputs_full = pipeline("Godot SSR inputs at full size", &INPUTS, INPUTS_FULL_ENTRY);
        let downsample = pipeline("Godot SSR downsample", &DOWNSAMPLE, MAIN_ENTRY);
        let hiz = pipeline("Godot SSR hi-z", &HIZ, MAIN_ENTRY);
        let trace = pipeline("Godot SSR main", &TRACE, MAIN_ENTRY);
        let temporal = pipeline("Godot SSR temporal", &TEMPORAL, MAIN_ENTRY);
        let filter = pipeline("Godot SSR roughness filter", &FILTER, MAIN_ENTRY);
        let resolve_half = pipeline("Godot SSR resolve", &RESOLVE, RESOLVE_HALF_ENTRY);
        let resolve_full = pipeline(
            "Godot SSR resolve at full size",
            &RESOLVE,
            RESOLVE_FULL_ENTRY,
        );
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Godot SSR linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let view = uniform("Godot SSR view", std::mem::size_of::<[[f32; 4]; 4]>());
        let scene_data = uniform("Godot SSR scene data", std::mem::size_of::<SceneData>());
        let trace_params = uniform("Godot SSR parameters", std::mem::size_of::<TraceParams>());
        let temporal_params = uniform(
            "Godot SSR temporal parameters",
            std::mem::size_of::<TemporalParams>(),
        );
        let targets = None;
        let groups = None;
        let history = StageHistory::default();
        let inputs = inputs_half.zip(inputs_full);
        let resolve = resolve_half.zip(resolve_full);
        inputs
            .zip(downsample)
            .zip(hiz)
            .zip(trace)
            .zip(temporal)
            .zip(filter)
            .zip(resolve)
            .map(
                move |(
                    ((((((inputs_half, inputs_full), downsample), hiz), trace), temporal), filter),
                    (resolve_half, resolve_full),
                )| Self {
                    inputs_half,
                    inputs_full,
                    downsample,
                    hiz,
                    trace,
                    temporal,
                    filter,
                    resolve_half,
                    resolve_full,
                    linear,
                    view,
                    scene_data,
                    trace_params,
                    temporal_params,
                    targets,
                    groups,
                    history,
                },
            )
    }

    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }

    /// What its last frame traced from, the normal-roughness buffer at full
    /// resolution (perceptual roughness in alpha), and its result.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn traced_from_and_result(&self) -> Option<[&wgpu::TextureView; 2]> {
        let targets = self.targets.as_ref()?;
        Some([&targets.normal_roughness, &targets.output])
    }

    /// Empty groups for `targets`.
    fn groups(&self, targets: &Targets) -> Groups {
        let half = targets.half;
        let group =
            |pipeline: &wgpu::ComputePipeline| CachedGroup::new(pipeline.get_bind_group_layout(0));
        let chain = |pipeline, levels: u32| (1..levels).map(|_| group(pipeline)).collect();
        let resolve = if half {
            &self.resolve_half
        } else {
            &self.resolve_full
        };
        Groups {
            inputs: group(if half {
                &self.inputs_half
            } else {
                &self.inputs_full
            }),
            downsample: group(&self.downsample),
            hiz: chain(&self.hiz, targets.hiz_levels),
            trace: group(&self.trace),
            temporal: [group(&self.temporal), group(&self.temporal)],
            filter: [
                chain(&self.filter, targets.mipmaps),
                chain(&self.filter, targets.mipmaps),
            ],
            resolve: [group(resolve), group(resolve)],
        }
    }

    /// Traces `input` at `size`, at half resolution with `half`, and returns
    /// each receiver's reflected radiance premultiplied by the confidence in
    /// it (rgb) and that confidence (a), at `size`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: [u32; 2],
        half: bool,
        input: Inputs<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        let resized = self
            .targets
            .as_ref()
            .is_none_or(|t| t.full != size || t.half != half);
        if resized {
            let targets = Targets::new(device, size, half);
            self.groups = Some(self.groups(&targets));
            self.targets = Some(targets);
            self.history.forget();
        }
        // As with world rays, history continues from the last finished
        // frame where the stage ran in it (F-4).
        let run = self.history.begin(&input.frame, resized);
        let current = run.current;
        let continues = run.count > 0;
        let t = self.targets.as_ref().unwrap();
        crate::counters::write_buffer(
            queue,
            &self.temporal_params,
            0,
            bytemuck::bytes_of(&TemporalParams::new(
                &input.camera,
                &input.frame,
                continues,
                t.size,
            )),
        );
        // Godot's projection with its depth correction flips y into
        // Vulkan's downward NDC, so uv = ndc * 0.5 + 0.5 in its shaders.
        // SGL3D's is already reversed-Z in [0, 1] with y up.
        let flip = Mat4::from_diagonal(Vec4::new(1., -1., 1., 1.));
        let projection = flip * Mat4::from_cols_array_2d(&input.camera.proj);
        crate::counters::write_buffer(
            queue,
            &self.view,
            0,
            bytemuck::cast_slice(&input.camera.view),
        );
        crate::counters::write_buffer(
            queue,
            &self.scene_data,
            0,
            bytemuck::bytes_of(&SceneData {
                projection: projection.to_cols_array_2d(),
                inv_projection: projection.inverse().to_cols_array_2d(),
                // The rays read this frame's radiance.
                reprojection: Mat4::IDENTITY.to_cols_array_2d(),
                eye_offset: [0.; 4],
            }),
        );
        crate::counters::write_buffer(
            queue,
            &self.trace_params,
            0,
            bytemuck::bytes_of(&TraceParams {
                screen_size: t.size.map(|v| v as i32),
                mipmaps: t.mipmaps as i32,
                num_steps: MAX_STEPS,
                distance_fade: FADE_OUT,
                curve_fade_in: FADE_IN,
                depth_tolerance: DEPTH_TOLERANCE,
                orthogonal: 0,
            }),
        );
        let groups = self.groups.as_mut().unwrap();
        let view = wgpu::BindingResource::TextureView;
        // Every dispatch of the stage, with no encoder command between
        // them, each in the timing group its label names.
        let mut passes = ComputeGroups::new(encoder, timing, "Godot SSR");
        let passes = &mut passes;
        let dispatch = |passes: &mut ComputeGroups<'_>,
                        pipeline: &wgpu::ComputePipeline,
                        group: &mut CachedGroup,
                        label: &'static str,
                        entries: &[(u32, wgpu::BindingResource)],
                        grid: [u32; 2]| {
            let group = group.get(device, label, entries);
            let pass = passes.group(label);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(grid[0].div_ceil(8), grid[1].div_ceil(8), 1);
        };
        let mip_size = |m: u32| t.size.map(|v| (v >> m).max(1));
        // SGL3D: Godot's inputs at full resolution. At full size the depth is
        // written straight into the hierarchy (Godot's "SSR Copy Depth"), the
        // last entry; at half size the downsample starts it from the surface
        // depth, and the inputs write no depth.
        let inputs = [
            (0, view(input.normal)),
            (1, view(input.material)),
            (2, view(input.f0)),
            (3, view(input.depth)),
            (4, self.view.as_entire_binding()),
            (5, view(&t.normal_roughness)),
            (7, view(input.opaque_depth)),
            (8, view(input.receivers)),
            (9, view(input.covered)),
            (6, view(&t.hiz_mips[0])),
        ];
        let (inputs_pipeline, inputs) = if t.half {
            (&self.inputs_half, &inputs[..inputs.len() - 1])
        } else {
            (&self.inputs_full, &inputs[..])
        };
        dispatch(
            passes,
            inputs_pipeline,
            &mut groups.inputs,
            "Godot SSR inputs",
            inputs,
            t.full,
        );
        let receiver_depth = t.receiver_depth_half.as_ref().unwrap_or(&t.hiz_mips[0]);
        if let (Some(normal_roughness_half), Some(motion_half)) =
            (&t.normal_roughness_half, &t.motion_half)
        {
            dispatch(
                passes,
                &self.downsample,
                &mut groups.downsample,
                "Godot SSR downsample",
                &[
                    (0, view(input.depth)),
                    (1, view(&t.normal_roughness)),
                    (2, view(&t.hiz_mips[0])),
                    (3, view(normal_roughness_half)),
                    (4, view(input.motion)),
                    (5, view(motion_half)),
                    (6, view(receiver_depth)),
                ],
                t.size,
            );
        }
        {
            // A chain's levels are dispatches, each from the level before
            // it, where Godot's begin a pass a level.
            let label = "Godot SSR hi-z";
            let pass = passes.group(label);
            pass.set_pipeline(&self.hiz);
            for (m, group) in (1..t.hiz_levels as usize).zip(&mut groups.hiz) {
                let entries = [(0, view(&t.hiz_mips[m - 1])), (1, view(&t.hiz_mips[m]))];
                pass.set_bind_group(0, group.get(device, label, &entries), &[]);
                let [x, y] = mip_size(m as u32);
                pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1);
            }
        }
        let normal_roughness = t
            .normal_roughness_half
            .as_ref()
            .unwrap_or(&t.normal_roughness);
        let motion = t.motion_half.as_ref().unwrap_or(input.motion);
        dispatch(
            passes,
            &self.trace,
            &mut groups.trace,
            "Godot SSR main",
            &[
                (0, view(input.radiance)),
                (1, view(&t.hiz)),
                (2, view(normal_roughness)),
                (3, view(&t.traced)),
                (4, view(&t.mip_level)),
                (5, self.scene_data.as_entire_binding()),
                (6, self.trace_params.as_entire_binding()),
                (7, wgpu::BindingResource::Sampler(&self.linear)),
                (8, view(&t.reprojection)),
                (9, view(receiver_depth)),
            ],
            t.size,
        );
        dispatch(
            passes,
            &self.temporal,
            &mut groups.temporal[current],
            "Godot SSR temporal",
            &[
                (0, view(&t.traced)),
                (1, view(&t.history_mips[1 - current][0])),
                (2, view(&t.reprojection)),
                (3, view(motion)),
                (4, view(receiver_depth)),
                (5, view(&t.depth_history[1 - current])),
                (6, view(normal_roughness)),
                (7, wgpu::BindingResource::Sampler(&self.linear)),
                (8, self.temporal_params.as_entire_binding()),
                (9, view(&t.history_mips[current][0])),
                (10, view(&t.depth_history[current])),
            ],
            t.size,
        );
        // The accumulated hits are Godot's `RB_SSR`: its mips are filtered
        // in the half this frame wrote, which the resolve reads.
        let ssr = &t.history[current];
        let ssr_mips = &t.history_mips[current];
        {
            let label = "Godot SSR roughness filter";
            let pass = passes.group(label);
            pass.set_pipeline(&self.filter);
            for (m, group) in (1..t.mipmaps as usize).zip(&mut groups.filter[current]) {
                let entries = [
                    (0, view(&ssr_mips[m - 1])),
                    (1, view(&ssr_mips[m])),
                    (2, t.filter_params[m].as_entire_binding()),
                    (3, wgpu::BindingResource::Sampler(&self.linear)),
                ];
                pass.set_bind_group(0, group.get(device, label, &entries), &[]);
                let [x, y] = mip_size(m as u32);
                pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1);
            }
        }
        if let Some(normal_roughness_half) = &t.normal_roughness_half {
            dispatch(
                passes,
                &self.resolve_half,
                &mut groups.resolve[current],
                "Godot SSR resolve",
                &[
                    (0, view(input.depth)),
                    (1, view(&t.normal_roughness)),
                    (2, view(receiver_depth)),
                    (3, view(normal_roughness_half)),
                    (4, view(ssr)),
                    (5, view(&t.mip_level)),
                    (6, view(&t.output)),
                    (7, wgpu::BindingResource::Sampler(&self.linear)),
                ],
                t.full,
            );
        } else {
            dispatch(
                passes,
                &self.resolve_full,
                &mut groups.resolve[current],
                "Godot SSR resolve",
                &[
                    (4, view(ssr)),
                    (5, view(&t.mip_level)),
                    (6, view(&t.output)),
                    (7, wgpu::BindingResource::Sampler(&self.linear)),
                ],
                t.full,
            );
        }
        &t.output
    }
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 4] {
    use crate::shading::layout_tests::mirror;
    [
        mirror!(
            "godot_reflections_trace",
            "SceneData",
            SceneData,
            [projection, inv_projection, reprojection, eye_offset]
        ),
        mirror!(
            "godot_reflections_trace",
            "Params",
            TraceParams,
            [
                screen_size,
                mipmaps,
                num_steps,
                distance_fade,
                curve_fade_in,
                depth_tolerance,
                orthogonal,
            ]
        ),
        mirror!(
            "godot_reflections_temporal",
            "TemporalParams",
            TemporalParams,
            [
                reprojection,
                size,
                previous_near,
                near,
                flags,
                padding,
                jitter_delta,
                padding_jitter
            ]
        ),
        mirror!(
            "godot_reflections_filter",
            "Params",
            FilterParams,
            [screen_size, mip_level, pad]
        ),
    ]
}

/// The constants with WGSL twins.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 2] {
    use crate::shading::layout_tests::Constant;
    [
        Constant::new(
            "godot_reflections_temporal",
            "TEMPORAL_CONTINUES",
            naga::Literal::U32(TEMPORAL_CONTINUES),
        ),
        Constant::new(
            "godot_reflections_trace",
            "ROUGHNESS_CUTOFF",
            naga::Literal::F32(ROUGHNESS_CUTOFF),
        ),
    ]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod hdr_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod temporal_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod history_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod trace_tests;
