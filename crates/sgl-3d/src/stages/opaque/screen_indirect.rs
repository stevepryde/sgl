//! Screen-space indirect light: the opaque stage's bounce sources, gather,
//! accumulation and filter at half the render size before opaque lighting in
//! the two-pass form, plus post-lighting full-size radiance capture for the
//! next frame (the architecture's Screen-space indirect light, D-65, D-103,
//! D-153). See screen_indirect/README.md.
use crate::settings::ScreenSpaceIndirect;
use crate::shading::uniforms::ViewUniform;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::history::{HistoryFrame, Kept, StageRun};

/// The pass's seven dispatches.
pub(crate) static SCREEN_INDIRECT_PASS: crate::shading::Module = crate::shading::Module {
    name: "screen_indirect_pass",
    source: sgl_post_fx::embed_wgsl!("screen_indirect.wgsl"),
    deps: &[
        &crate::shading::GBUFFER,
        &crate::shading::SCREEN_INDIRECT,
        &super::ambient_occlusion::XE_GTAO_KERNELS,
    ],
};
/// The entry points its pipelines are created with.
pub(crate) const CAPTURE_ENTRY: &str = "capture_radiance";
pub(crate) const PREFILTER_ENTRY: &str = "prefilter_sources";
pub(crate) const PREFILTER_COARSE_ENTRY: &str = "prefilter_sources_coarse";
pub(crate) const GATHER_ENTRY: &str = "gather";
pub(crate) const TEMPORAL_ENTRY: &str = "temporal";
pub(crate) const FILTER_NEAR_ENTRY: &str = "filter_near";
pub(crate) const FILTER_MID_ENTRY: &str = "filter_mid";
pub(crate) const FILTER_FAR_ENTRY: &str = "filter_far";
/// Its timing group, which also holds the depth pyramid in a frame whose
/// ambient occlusion is off.
pub(crate) const TIMING_GROUP: &str = "screen-space indirect";

/// The reach in metres SSRT3 b38d821 (`SSRT_HDRP.cs` `radius`) clamps its
/// radius to, and the default it and Godot b130438's `ssil_radius` take.
const MIN_RADIUS: f32 = 1.;
const MAX_RADIUS: f32 = 25.;
const DEFAULT_RADIUS: f32 = 5.;
/// The most slices a pixel takes, the High level
/// (`SCREEN_INDIRECT_MOST_SLICES` in screen_indirect.wgsl).
const MOST_SLICES: u32 = 2;

/// The frame's reach for `radius` metres: clamped to `MIN_RADIUS..=MAX_RADIUS`,
/// NaN to `DEFAULT_RADIUS`.
pub(crate) fn radius(radius: f32) -> f32 {
    if radius.is_nan() {
        DEFAULT_RADIUS
    } else {
        radius.clamp(MIN_RADIUS, MAX_RADIUS)
    }
}

/// The slices of `level`, each of SSRT3's twelve steps a side: its default,
/// one, at Low, and two at High.
fn slices(level: ScreenSpaceIndirect) -> u32 {
    match level {
        ScreenSpaceIndirect::Off | ScreenSpaceIndirect::Low => 1,
        ScreenSpaceIndirect::High => MOST_SLICES,
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view: [[f32; 4]; 4],
    size: [u32; 2],
    half_size: [u32; 2],
    pixel_size: [f32; 2],
    ndc_mul: [f32; 2],
    ndc_add: [f32; 2],
    jitter_delta: [f32; 2],
    radius: f32,
    slices: u32,
    noise_index: u32,
    reset: u32,
}

/// `ScreenIndirectView` in shading/screen_indirect.wgsl: the camera of the
/// frame the kept result was written in, in this frame's render frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct KeptView {
    /// World to view, rotation only, by column.
    pub rotation: [[f32; 4]; 3],
    pub projection_scale: [f32; 2],
    pub render_size: [f32; 2],
    pub jitter: [f32; 2],
    pub padding: [f32; 2],
}

impl KeptView {
    /// `camera`'s, for a kept result of a render of `size`.
    fn of(camera: &crate::view::history::CameraFrame, size: [u32; 2]) -> Self {
        let view = camera.view;
        Self {
            rotation: [view.x_axis, view.y_axis, view.z_axis].map(|axis| {
                let mut column = axis.to_array();
                column[3] = 0.;
                column
            }),
            projection_scale: [camera.projection.x_axis.x, camera.projection.y_axis.y],
            render_size: size.map(|extent| extent as f32),
            jitter: camera.jitter,
            padding: [0.; 2],
        }
    }
}

/// The bounce sources' levels (`SCREEN_INDIRECT_SOURCE_MIPS`): seven levels
/// (2×2 through 128×128 full-size pixels) so far march steps at 1080p–4K read
/// step-width-matched area-averaged bounce sources without aliasing compact HDR
/// emitters.
const SOURCE_MIPS: u32 = 7;
/// The level-0 texels the last level's texel is made of, a side.
const SOURCE_FOOTPRINT: u32 = 1 << (SOURCE_MIPS - 1);

/// The pass's targets at half of `size`: the bounce sources and a view of
/// each of their levels; the frame's gather; the pairs of
/// the accumulated light, of the moments and of the kept result
/// (shading/screen_indirect.wgsl), whose halves alternate together; what
/// guides the filter; and the light its first pass hands on. Its second
/// pass writes its light over the gather, which the accumulation has taken
/// by then.
struct Targets {
    size: [u32; 2],
    half: [u32; 2],
    /// Full-size packed lit radiance (rgb9e5 in x, view depth in y) captured
    /// after opaque lighting so the next frame gathers same-frame SSIL before
    /// its lighting pass, parity-paired for unfinished-frame invariance (SI-6).
    radiance: [wgpu::TextureView; 2],
    sources: wgpu::TextureView,
    source_levels: [wgpu::TextureView; SOURCE_MIPS as usize],
    gathered: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    moments: [wgpu::TextureView; 2],
    guide: wgpu::TextureView,
    filtered: wgpu::TextureView,
    kept: [wgpu::TextureView; 2],
}

impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let half = size.map(|extent| extent.div_ceil(2).max(1));
        let make_sized = |label, extent: [u32; 2], format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: extent[0],
                        height: extent[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let make = |label, format| make_sized(label, half, format);
        let light = wgpu::TextureFormat::Rgba16Float;
        // Pairs of half floats, and a receiver's depth whole, one load each.
        let packed = wgpu::TextureFormat::Rgba32Uint;
        let radiance_format = wgpu::TextureFormat::Rg32Uint;
        // Each side a multiple of the last level's footprint, so every level
        // covers the half-size frame exactly: the shader takes each level's
        // size from the texture, its one owner.
        let sources = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screen-space indirect bounce sources"),
            size: wgpu::Extent3d {
                width: half[0].next_multiple_of(SOURCE_FOOTPRINT),
                height: half[1].next_multiple_of(SOURCE_FOOTPRINT),
                depth_or_array_layers: 1,
            },
            mip_level_count: SOURCE_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        Self {
            size,
            half,
            radiance: std::array::from_fn(|_| {
                make_sized(
                    "screen-space indirect captured radiance",
                    size,
                    radiance_format,
                )
            }),
            source_levels: std::array::from_fn(|level| {
                sources.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level as u32,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            }),
            sources: sources.create_view(&Default::default()),
            gathered: make("screen-space indirect gathered light", light),
            history: std::array::from_fn(|_| {
                make("screen-space indirect accumulated light", light)
            }),
            moments: std::array::from_fn(|_| make("screen-space indirect moments", packed)),
            guide: make("screen-space indirect filter guide", packed),
            filtered: make("screen-space indirect filtered light", light),
            kept: std::array::from_fn(|_| make("screen-space indirect kept light", packed)),
        }
    }
}

/// What the frame's camera lighting reads: this frame's filtered result and
/// its view.
#[derive(Clone, Copy)]
pub(crate) struct KeptRead<'a> {
    pub kept: &'a wgpu::TextureView,
    pub view: &'a wgpu::Buffer,
    /// Which half of the pair `kept` is, for the reader's cached groups.
    pub half: usize,
}

/// What the frame's own inputs the pre-lighting pass reads.
pub(crate) struct Inputs<'a> {
    pub depth_pyramid: &'a wgpu::TextureView,
    pub hilbert: &'a wgpu::TextureView,
    pub normals: &'a wgpu::TextureView,
    pub motion: &'a wgpu::TextureView,
}

/// The pass's programs, apart from the kept result, which selects the
/// camera lighting's pipeline whether or not they are compiled yet.
struct Programs {
    capture: wgpu::ComputePipeline,
    prefilter: wgpu::ComputePipeline,
    prefilter_coarse: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    filter_near: wgpu::ComputePipeline,
    filter_mid: wgpu::ComputePipeline,
    filter_far: wgpu::ComputePipeline,
    /// Cached bind groups per parity half (AR-14).
    groups: Groups,
}

struct Groups {
    capture: [CachedGroup; 2],
    prefilter: [CachedGroup; 2],
    prefilter_coarse: CachedGroup,
    gather: [CachedGroup; 2],
    temporal: [CachedGroup; 2],
    filter_near: [CachedGroup; 2],
    filter_mid: CachedGroup,
    filter_far: [CachedGroup; 2],
}

/// The set's name for its compile job.
const LABEL: &str = "screen-space indirect light";

pub(crate) struct ScreenIndirect {
    programs: Compiled<Programs>,
    params: wgpu::Buffer,
    /// Previous frame's camera, for temporal reprojection.
    kept_view: wgpu::Buffer,
    /// Current frame's camera, for same-frame bilateral upsampling in lighting.
    current_view: wgpu::Buffer,
    targets: Option<Targets>,
    /// The run, level and radius of the last finished frame's pass (SI-1,
    /// SI-6).
    history: Kept<(StageRun, ScreenSpaceIndirect, f32)>,
}

impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let module = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("screen-space indirect light"),
                source: wgpu::ShaderSource::Wgsl(
                    crate::shading::compose(&[&SCREEN_INDIRECT_PASS]).into(),
                ),
            });
        let pipeline = |entry| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Creation::array([
            pipeline(CAPTURE_ENTRY),
            pipeline(PREFILTER_ENTRY),
            pipeline(PREFILTER_COARSE_ENTRY),
            pipeline(GATHER_ENTRY),
            pipeline(TEMPORAL_ENTRY),
            pipeline(FILTER_NEAR_ENTRY),
            pipeline(FILTER_MID_ENTRY),
            pipeline(FILTER_FAR_ENTRY),
        ])
        // The groups' layouts are the pipelines', so they are made once
        // those are.
        .map(
            |[
                capture,
                prefilter,
                prefilter_coarse,
                gather,
                temporal,
                filter_near,
                filter_mid,
                filter_far,
            ]| {
                let group = |pipeline: &wgpu::ComputePipeline| {
                    CachedGroup::new(pipeline.get_bind_group_layout(0))
                };
                let groups = Groups {
                    capture: [group(&capture), group(&capture)],
                    prefilter: [group(&prefilter), group(&prefilter)],
                    prefilter_coarse: group(&prefilter_coarse),
                    gather: [group(&gather), group(&gather)],
                    temporal: [group(&temporal), group(&temporal)],
                    filter_near: [group(&filter_near), group(&filter_near)],
                    filter_mid: group(&filter_mid),
                    filter_far: [group(&filter_far), group(&filter_far)],
                };
                Self {
                    capture,
                    prefilter,
                    prefilter_coarse,
                    gather,
                    temporal,
                    filter_near,
                    filter_mid,
                    filter_far,
                    groups,
                }
            },
        )
    }
}

impl ScreenIndirect {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub(crate) fn forget_inputs(&mut self) {
        if let Some(programs) = self.programs.ready_mut() {
            let groups = &mut programs.groups;
            for group in [
                &mut groups.prefilter_coarse,
                &mut groups.filter_mid,
            ]
            .into_iter()
            .chain(&mut groups.capture)
            .chain(&mut groups.prefilter)
            .chain(&mut groups.gather)
            .chain(&mut groups.temporal)
            .chain(&mut groups.filter_near)
            .chain(&mut groups.filter_far)
            {
                group.forget();
            }
        }
    }

    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let uniform = |label, size| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        Self {
            programs: Compiled::default(),
            params: uniform(
                "screen-space indirect parameters",
                std::mem::size_of::<Params>() as u64,
            ),
            kept_view: uniform(
                "screen-space indirect kept view",
                std::mem::size_of::<KeptView>() as u64,
            ),
            current_view: uniform(
                "screen-space indirect current view",
                std::mem::size_of::<KeptView>() as u64,
            ),
            targets: None,
            history: Kept::default(),
        }
    }

    /// Begins a frame of a render of `size` whose history is `history`,
    /// with the pass running as `settings` says: leaves the frame's run
    /// and returns whether a previous frame's captured radiance exists so
    /// this frame will compute and read same-frame SSIL (SI-1).
    pub(crate) fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        settings: crate::view::effective::ScreenIndirect,
        size: [u32; 2],
        history: &HistoryFrame,
    ) -> bool {
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(Targets::new(device, size));
            self.history.forget();
        }
        let last = self.history.last();
        // Another level or radius restarts it (SI-1). The pyramid's radius
        // does not: the pass reads its first level alone, the view depth.
        let continues = history.valid
            && last.is_some_and(|&(_, level, radius)| {
                (level, radius) == (settings.level, settings.radius)
            });
        let run = StageRun::after(last.map(|(run, ..)| run), continues);
        self.history.leave((run, settings.level, settings.radius));
        crate::counters::write_buffer(
            queue,
            &self.current_view,
            0,
            bytemuck::bytes_of(&KeptView::of(&history.camera, size)),
        );
        let Some(previous) = history.previous_camera.filter(|_| run.count > 0) else {
            return false;
        };
        crate::counters::write_buffer(
            queue,
            &self.kept_view,
            0,
            bytemuck::bytes_of(&KeptView::of(&previous, size)),
        );
        true
    }

    /// What this frame's camera lighting reads after `encode` wrote it:
    /// this frame's filtered result and current view.
    pub(crate) fn read(&self) -> Option<KeptRead<'_>> {
        let &(run, ..) = self.history.left()?;
        if run.count == 0 {
            return None;
        }
        let half = run.current;
        Some(KeptRead {
            kept: &self.targets.as_ref()?.kept[half],
            view: &self.current_view,
            half,
        })
    }

    fn write_params(
        &self,
        queue: &wgpu::Queue,
        view: &ViewUniform,
        history: &HistoryFrame,
        settings: crate::view::effective::ScreenIndirect,
        reset: bool,
    ) {
        let targets = self.targets.as_ref().unwrap();
        let projection = view.projection;
        let tan_half = [1. / projection[0][0], 1. / projection[1][1]];
        let size = targets.size;
        let camera = history.camera;
        let previous = history.previous_camera.unwrap_or(camera);
        let params = Params {
            view: view.view,
            size,
            half_size: targets.half,
            pixel_size: [1. / size[0] as f32, 1. / size[1] as f32],
            ndc_mul: [2. * tan_half[0], -2. * tan_half[1]],
            // As ambient occlusion's: the raster's subpixel offset undone.
            ndc_add: [
                -tan_half[0] * (1. + 2. * view.jitter[0]),
                tan_half[1] * (1. - 2. * view.jitter[1]),
            ],
            // As ambient occlusion's history: the previous frame's pixel
            // grid where the current pixel's surface stood.
            jitter_delta: [
                (previous.jitter[0] - camera.jitter[0]) * 0.5,
                (camera.jitter[1] - previous.jitter[1]) * 0.5,
            ],
            radius: settings.radius,
            slices: slices(settings.level),
            noise_index: history.frames,
            reset: u32::from(reset),
        };
        crate::counters::write_buffer(queue, &self.params, 0, bytemuck::bytes_of(&params));
    }

    /// Runs this frame's bounce sources, gather, accumulation and filter
    /// before opaque lighting, reading the previous finished frame's
    /// captured radiance (`targets.radiance[1 - current]`) and writing this
    /// frame's result (`targets.kept[current]`). Returns whether this frame
    /// wrote a result for camera lighting to bind.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs<'_>,
        view: &ViewUniform,
        history: &HistoryFrame,
        settings: crate::view::effective::ScreenIndirect,
        timing: Option<&crate::timing::GpuTiming>,
    ) -> bool {
        let &(run, ..) = self
            .history
            .left()
            .expect("the frame began the pass (`begin`)");
        // Write params unconditionally so capture_radiance after lighting
        // always has valid frame dimensions, even on frame 0 / cut / resize.
        // On run.count == 1, previous radiance exists (from frame 0) while
        // temporal history does not yet, so reset = true.
        self.write_params(queue, view, history, settings, run.count <= 1);
        let Some(_) = self.programs.get(compiler, LABEL, || Programs::new) else {
            return false;
        };
        if run.count == 0 {
            return false;
        }
        self.dispatch_passes(device, encoder, inputs, run.current, timing);
        true
    }

    /// Dispatches the six half-resolution compute passes (prefilter, gather,
    /// temporal, and the three à-trous filter passes) into `current`, reading
    /// previous captured radiance and history from `1 - current`.
    fn dispatch_passes(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs<'_>,
        current: usize,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let targets = self.targets.as_ref().unwrap();
        let programs = self.programs.ready_mut().unwrap();
        let params = || (0, self.params.as_entire_binding());
        let texture = |binding, view| (binding, wgpu::BindingResource::TextureView(view));
        let workgroups = targets.half.map(|extent| extent.div_ceil(8));
        let source_extent = targets
            .half
            .map(|extent| extent.next_multiple_of(SOURCE_FOOTPRINT));
        let prefilter_workgroups = source_extent.map(|extent| extent.div_ceil(8));
        let coarse_workgroups = source_extent.map(|extent| (extent / 16).div_ceil(8));
        let groups = &mut programs.groups;
        let group = groups.prefilter[current].get(
            device,
            "screen-space indirect bounce sources",
            &[
                params(),
                texture(1, inputs.depth_pyramid),
                texture(2, inputs.normals),
                texture(12, inputs.motion),
                texture(25, &targets.radiance[1 - current]),
                texture(5, &targets.source_levels[0]),
                texture(6, &targets.source_levels[1]),
                texture(7, &targets.source_levels[2]),
                texture(8, &targets.source_levels[3]),
            ],
        );
        dispatch(
            encoder,
            &programs.prefilter,
            group,
            prefilter_workgroups,
            timing,
        );
        let group = groups.prefilter_coarse.get(
            device,
            "screen-space indirect coarse bounce sources",
            &[
                params(),
                texture(9, &targets.source_levels[3]),
                texture(5, &targets.source_levels[4]),
                texture(6, &targets.source_levels[5]),
                texture(7, &targets.source_levels[6]),
            ],
        );
        dispatch(
            encoder,
            &programs.prefilter_coarse,
            group,
            coarse_workgroups,
            timing,
        );
        let group = groups.gather[current].get(
            device,
            "screen-space indirect gather",
            &[
                params(),
                texture(1, inputs.depth_pyramid),
                texture(2, inputs.normals),
                texture(4, inputs.hilbert),
                texture(9, &targets.sources),
                texture(12, inputs.motion),
                texture(25, &targets.radiance[1 - current]),
                texture(10, &targets.gathered),
            ],
        );
        dispatch(encoder, &programs.gather, group, workgroups, timing);
        let group = groups.temporal[current].get(
            device,
            "screen-space indirect accumulation",
            &[
                params(),
                texture(1, inputs.depth_pyramid),
                texture(2, inputs.normals),
                texture(11, &targets.gathered),
                texture(12, inputs.motion),
                texture(13, &targets.kept[1 - current]),
                (14, self.kept_view.as_entire_binding()),
                texture(15, &targets.history[1 - current]),
                texture(16, &targets.moments[1 - current]),
                texture(17, &targets.history[current]),
                texture(18, &targets.moments[current]),
                texture(19, &targets.guide),
            ],
        );
        dispatch(encoder, &programs.temporal, group, workgroups, timing);
        // The filter: the accumulated light into the filtered target, that
        // over the gather, and that into this frame's kept result.
        let group = groups.filter_near[current].get(
            device,
            "screen-space indirect first filter",
            &[
                params(),
                texture(20, &targets.guide),
                texture(21, &targets.history[current]),
                texture(22, &targets.filtered),
            ],
        );
        dispatch(encoder, &programs.filter_near, group, workgroups, timing);
        let group = groups.filter_mid.get(
            device,
            "screen-space indirect second filter",
            &[
                params(),
                texture(20, &targets.guide),
                texture(21, &targets.filtered),
                texture(22, &targets.gathered),
            ],
        );
        dispatch(encoder, &programs.filter_mid, group, workgroups, timing);
        let group = groups.filter_far[current].get(
            device,
            "screen-space indirect last filter",
            &[
                params(),
                texture(20, &targets.guide),
                texture(21, &targets.gathered),
                texture(23, &targets.kept[current]),
            ],
        );
        dispatch(encoder, &programs.filter_far, group, workgroups, timing);
    }

    /// Captures this frame's lit colour and view depth after opaque lighting
    /// into `targets.radiance[current]` for the next frame's pre-lighting
    /// bounce sources.
    pub(crate) fn capture_radiance(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_pyramid: &wgpu::TextureView,
        color: &wgpu::TextureView,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let Some(&(run, ..)) = self.history.left() else {
            return;
        };
        self.capture_into(device, encoder, depth_pyramid, color, run.current, timing);
    }

    fn capture_into(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_pyramid: &wgpu::TextureView,
        color: &wgpu::TextureView,
        slot: usize,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let Some(programs) = self.programs.ready_mut() else {
            return;
        };
        let Some(targets) = self.targets.as_ref() else {
            return;
        };
        let workgroups = targets.size.map(|extent| extent.div_ceil(8));
        let group = programs.groups.capture[slot].get(
            device,
            "screen-space indirect capture radiance",
            &[
                (0, self.params.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(depth_pyramid)),
                (3, wgpu::BindingResource::TextureView(color)),
                (
                    24,
                    wgpu::BindingResource::TextureView(&targets.radiance[slot]),
                ),
            ],
        );
        dispatch(encoder, &programs.capture, group, workgroups, timing);
    }

    /// Isolated unit-test helper: captures `color` into the opposite radiance
    /// slot (`1 - run.current`) and dispatches the six half-resolution passes
    /// directly (discarding temporal history when `run.count == 0`).
    #[cfg(all(test, not(target_arch = "wasm32")))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_for_test(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs<'_>,
        color: &wgpu::TextureView,
        view: &ViewUniform,
        history: &HistoryFrame,
        settings: crate::view::effective::ScreenIndirect,
    ) {
        let &(run, ..) = self
            .history
            .left()
            .expect("the frame began the pass (`begin`)");
        self.write_params(queue, view, history, settings, run.count == 0);
        let Some(_) = self.programs.get(compiler, LABEL, || Programs::new) else {
            return;
        };
        self.capture_into(
            device,
            encoder,
            inputs.depth_pyramid,
            color,
            1 - run.current,
            None,
        );
        self.dispatch_passes(device, encoder, inputs, run.current, None);
    }

    /// Asks for the programs in a planning pass that cannot encode the
    /// pass yet (its depth pyramid's stage is still compiling).
    pub(crate) fn plan(&mut self, compiler: &Compiler) {
        self.programs.get(compiler, LABEL, || Programs::new);
    }

    /// Settles the last render's run: see `Kept::settle`.
    pub(crate) fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }

    /// Whether it holds its targets.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn holds_targets(&self) -> bool {
        self.targets.is_some()
    }

    /// The kept result the last finished frame wrote, which the current
    /// frame's temporal pass reads (`1 - run.current`).
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn previous_kept(&self) -> Option<(usize, &wgpu::TextureView)> {
        let &(run, ..) = self.history.left()?;
        if run.count == 0 {
            return None;
        }
        let half = 1 - run.current;
        Some((half, &self.targets.as_ref()?.kept[half]))
    }

    /// The kept result the last encoded frame wrote.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn written(&self) -> Option<&wgpu::TextureView> {
        let &(run, ..) = self.history.left()?;
        Some(&self.targets.as_ref()?.kept[run.current])
    }

    /// The light and coverage the last encoded frame accumulated, before
    /// the filter: a restarting frame's own gather.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn accumulated(&self) -> Option<&wgpu::TextureView> {
        let &(run, ..) = self.history.left()?;
        Some(&self.targets.as_ref()?.history[run.current])
    }
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    workgroups: [u32; 2],
    timing: Option<&crate::timing::GpuTiming>,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("screen-space indirect light"),
        timestamp_writes: timing.and_then(|t| t.compute_pass(TIMING_GROUP)),
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(workgroups[0], workgroups[1], 1);
}

/// The constants with WGSL twins.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 3] {
    [
        ("SCREEN_INDIRECT_MOST_SLICES", MOST_SLICES),
        ("SCREEN_INDIRECT_SOURCE_MIPS", SOURCE_MIPS),
        // Ambient occlusion's table, which the gather's noise reads.
        (
            "SCREEN_INDIRECT_HILBERT_WIDTH",
            super::ambient_occlusion::HILBERT_WIDTH,
        ),
    ]
    .map(|(name, value)| {
        crate::shading::layout_tests::Constant::new(
            "screen_indirect_pass",
            name,
            naga::Literal::U32(value),
        )
    })
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 2] {
    [
        crate::shading::layout_tests::mirror!(
            "screen_indirect_pass",
            "Params",
            Params,
            [
                view,
                size,
                half_size,
                pixel_size,
                ndc_mul,
                ndc_add,
                jitter_delta,
                radius,
                slices,
                noise_index,
                reset,
            ]
        ),
        crate::shading::layout_tests::mirror!(
            "screen_indirect_pass",
            "ScreenIndirectView",
            KeptView,
            [rotation, projection_scale, render_size, jitter, padding]
        ),
    ]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
