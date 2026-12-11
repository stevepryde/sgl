//! Exposure: the frame's one exposure, which FSR, bloom's first downsample
//! and the tone map read.
//! Fixed, it is `Exposure::stops`; automatic, it is Bevy's auto exposure
//! (`exposure.wgsl`): a 64-bin log-luminance histogram of the complete HDR
//! frame through the metering mask, then its filtered average, the
//! compensation curve and the adaptation at the authored speeds.
//!
//! Placement: Bevy meters after TAA and upscaling, at the output size,
//! before tone mapping. Here FSR needs the frame's exposure before it
//! runs, so metering reads the frame at the render size before
//! antialiasing, as Godot reduces luminance on its render-size internal
//! texture (b130438 `renderer_scene_render_rd.cpp` 570), which under FSR2
//! is the jittered frame (under TAA Godot resolves into it first), and as
//! AMD's own FSR auto exposure meters its jittered input. The histogram
//! sees the jittered, un-antialiased frame and no bloom; on a still view
//! the exposure moves less than one output code (E-3 in
//! `specs/sgl3d-history.md`). It meters every texel:
//! on Apple's GPUs it overlaps TAA, which does not wait for it, and metering
//! a strided lattice of 256×256 texels instead changed Hyperdrive's frame
//! time by nothing measurable (#235).
//!
//! Reads: the complete HDR frame at the render size (the composite), the
//! frame's exposure and frame time, and whether history continues.
//! Writes: its 1×1 R32Float exposure multiplier, and its adapted correction.
//! Honours: `FrameInput::exposure`.
//! Timing group: `exposure`.
//! History: the adapted correction, which takes its target when history
//! restarts or automatic exposure starts.
use crate::frame_input::{
    AutoExposure, CompensationCurve, Exposure as AuthoredExposure, MeteringMask,
};
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::frame::FrameContext;

/// The histogram and adaptation.
pub(crate) static EXPOSURE: crate::shading::Module = crate::shading::Module {
    name: "exposure",
    source: sgl_post_fx::embed_wgsl!("exposure.wgsl"),
    deps: &[&crate::shading::LUMINANCE],
};
/// The entry points the exposure's pipelines are created with.
pub(crate) const COMPUTE_HISTOGRAM_ENTRY: &str = "compute_histogram";
pub(crate) const COMPUTE_AVERAGE_ENTRY: &str = "compute_average";

/// Pixels per axis each histogram workgroup covers: a 16×16 workgroup where
/// each invocation steps a 4×4 strided tile (`HISTOGRAM_TILE_STEPS` in
/// `exposure.wgsl`).
const HISTOGRAM_TILE_SIZE: u32 = 64;

/// The exposure multiplier's format, which FSR reads as its exposure.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

// How auto exposure meters and adapts, Bevy's `AutoExposure` defaults
// (9d12036 `bevy_post_process/src/auto_exposure/settings.rs`). Metering
// follows `Exposure::stops`, so one fixed range serves every scene.
// The log2 luminance the histogram spans (Bevy's `range`). Luminance below
// it positions the percentile window without entering the average; above
// it counts in the highest bin. An empty average takes the minimum.
const MIN_LOG_LUMINANCE: f32 = -8.;
const MAX_LOG_LUMINANCE: f32 = 8.;
// The share of samples, from the darkest, metering ignores, and the share
// it keeps (Bevy's `filter`): the darkest and brightest 10% are outliers.
const FILTER_LOW: f32 = 0.1;
const FILTER_HIGH: f32 = 0.9;
/// How far in stops from the target the adaptation turns from linear to
/// exponential, against jitter when the target keeps moving slightly.
const EXPONENTIAL_TRANSITION_DISTANCE: f32 = 1.5;

/// `AutoExposure` in `exposure.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct AutoExposureUniform {
    min_log_lum: f32,
    inv_log_lum_range: f32,
    log_lum_range: f32,
    low_percent: f32,
    high_percent: f32,
    speed_up: f32,
    speed_down: f32,
    exponential_transition_distance: f32,
    correction_min: f32,
    correction_max: f32,
    delta_time: f32,
    stops: f32,
    reset: u32,
    compensation_points: u32,
    /// `exp2(stops)` and `exp2(min_log_lum)`, which the histogram would
    /// otherwise raise for every pixel it meters.
    stops_scale: f32,
    min_lum: f32,
    compensation: [[f32; 4]; CompensationCurve::MAX_POINTS / 2],
}

impl AutoExposureUniform {
    /// `automatic` after `stops` for a frame of `delta_time` seconds,
    /// restarting at the target when `reset`.
    fn new(automatic: &AutoExposure, stops: f32, delta_time: f32, reset: bool) -> Self {
        let log_lum_range = MAX_LOG_LUMINANCE - MIN_LOG_LUMINANCE;
        // Bevy's `correction_bounds`: an invalid range does not limit.
        let (correction_min, correction_max) = if automatic.correction_min.is_finite()
            && automatic.correction_max.is_finite()
            && automatic.correction_min <= automatic.correction_max
        {
            (automatic.correction_min, automatic.correction_max)
        } else {
            (f32::MIN, f32::MAX)
        };
        // A nonfinite or negative speed would make the stored correction
        // NaN, or walk it away from its target, until history restarts.
        let defaults = AutoExposure::default();
        let speed = |speed: f32, default| {
            if speed.is_finite() && speed >= 0. {
                speed
            } else {
                default
            }
        };
        let points = automatic.compensation.points();
        let mut compensation = [[0.; 4]; CompensationCurve::MAX_POINTS / 2];
        for (index, point) in points.iter().enumerate() {
            compensation[index / 2][index % 2 * 2..index % 2 * 2 + 2].copy_from_slice(point);
        }
        Self {
            min_log_lum: MIN_LOG_LUMINANCE,
            inv_log_lum_range: log_lum_range.recip(),
            log_lum_range,
            low_percent: FILTER_LOW,
            high_percent: FILTER_HIGH,
            speed_up: speed(automatic.speed_brighten, defaults.speed_brighten),
            speed_down: speed(automatic.speed_darken, defaults.speed_darken),
            exponential_transition_distance: EXPONENTIAL_TRANSITION_DISTANCE,
            correction_min,
            correction_max,
            // Finite, so a speed of 0 over an unbounded frame stays 0, not
            // 0 × ∞.
            delta_time: delta_time.min(f32::MAX),
            stops,
            reset: u32::from(reset),
            compensation_points: points.len() as u32,
            stops_scale: stops.exp2(),
            min_lum: MIN_LOG_LUMINANCE.exp2(),
            compensation,
        }
    }
}

/// The layouts this stage mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![mirror!(
        "exposure",
        "AutoExposure",
        AutoExposureUniform,
        [
            min_log_lum,
            inv_log_lum_range,
            log_lum_range,
            low_percent,
            high_percent,
            speed_up,
            speed_down,
            exponential_transition_distance,
            correction_min,
            correction_max,
            delta_time,
            stops,
            reset,
            compensation_points,
            stops_scale,
            min_lum,
            compensation,
        ]
    )]
}

/// The constant this stage shares with its shader.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 1] {
    [crate::shading::layout_tests::Constant::new(
        "exposure",
        "EXPOSURE_COMPENSATION_POINTS",
        naga::Literal::U32(CompensationCurve::MAX_POINTS as u32),
    )]
}

/// One frame's auto exposure.
#[derive(Clone, Copy)]
struct Metering<'a> {
    automatic: &'a AutoExposure,
    /// `Exposure::stops`.
    stops: f32,
    /// The frame's seconds.
    delta_time: f32,
    /// The correction takes its target.
    reset: bool,
}

pub(crate) struct Exposure {
    metering: Compiled<Meter>,
    exposure: wgpu::Texture,
    exposure_view: wgpu::TextureView,
    /// The fixed exposure last written, while exposure is fixed.
    fixed: Option<f32>,
    /// A switch to automatic exposure, retained until its frame finishes.
    pending_reset: bool,
}

struct Meter {
    histogram_pipeline: wgpu::ComputePipeline,
    average_pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    settings: wgpu::Buffer,
    histogram: wgpu::Buffer,
    correction: wgpu::Buffer,
    mask: wgpu::Texture,
    /// The mask `mask` holds.
    mask_weights: Option<MeteringMask>,
    /// One bind group per frame view metered, until the views are replaced.
    groups: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | usage,
        view_formats: &[],
    })
}

impl Meter {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("auto exposure"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&EXPOSURE]).into()),
        });
        let sampled = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("auto exposure"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                sampled(1),
                sampled(2),
                buffer(3, storage),
                buffer(4, storage),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("auto exposure"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let histogram_pipeline = pipeline(COMPUTE_HISTOGRAM_ENTRY);
        let average_pipeline = pipeline(COMPUTE_AVERAGE_ENTRY);
        let settings = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("auto exposure settings"),
                size: size_of::<AutoExposureUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let histogram = crate::counters::buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("auto exposure histogram"),
                contents: &[0; 64 * 4],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            },
        );
        let correction = crate::counters::buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("auto exposure correction"),
                contents: &[0; 4],
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let mask = texture(
            device,
            "metering mask",
            16,
            wgpu::TextureFormat::R8Unorm,
            wgpu::TextureUsages::empty(),
        );
        let mask_weights = None;
        let groups = Vec::new();
        histogram_pipeline.zip(average_pipeline).map(
            move |(histogram_pipeline, average_pipeline)| Self {
                histogram_pipeline,
                average_pipeline,
                settings,
                histogram,
                correction,
                mask,
                mask_weights,
                layout,
                groups,
            },
        )
    }
}

impl Exposure {
    pub fn new(device: &wgpu::Device) -> Self {
        let exposure = texture(
            device,
            "frame exposure",
            1,
            FORMAT,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        Self {
            exposure_view: exposure.create_view(&Default::default()),
            exposure,
            fixed: None,
            pending_reset: false,
            metering: Compiled::default(),
        }
    }

    /// The frame's exposure multiplier, 1×1 R32Float, which FSR reads.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.exposure
    }

    /// The frame's exposure multiplier, which bloom and the tone map read.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.exposure_view
    }

    /// Drops the bind groups of the frame views, which a resize replaces.
    pub fn forget_inputs(&mut self) {
        if let Some(meter) = self.metering.ready_mut() {
            meter.groups.clear();
        }
    }

    /// The exposure of `frame`, the complete HDR frame, as the frame's
    /// `exposure` asks.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>, frame: &wgpu::TextureView) {
        let AuthoredExposure { stops, automatic } = ctx.input.exposure;
        let Some(automatic) = automatic else {
            if self.fixed != Some(stops) {
                crate::counters::write_texture(
                    ctx.queue,
                    self.exposure.as_image_copy(),
                    bytemuck::bytes_of(&stops.exp2()),
                    wgpu::TexelCopyBufferLayout::default(),
                    self.exposure.size(),
                );
                self.fixed = Some(stops);
            }
            return;
        };
        // Automatic exposure restarts at its target with history, and when
        // it follows a fixed exposure.
        self.pending_reset |= self.fixed.take().is_some();
        let reset = !ctx.history.valid || self.pending_reset;
        self.meter(
            (ctx.device, ctx.compiler),
            ctx.queue,
            ctx.encoder,
            frame,
            Metering {
                automatic: &automatic,
                stops,
                delta_time: ctx.input.frame_time_ms.max(0.) / 1000.,
                reset,
            },
            ctx.timing,
        );
    }

    /// Confirms the last encoded frame's mode. An abandoned automatic frame
    /// leaves its switch from fixed pending until a frame is submitted.
    pub fn finish_frame(&mut self) {
        if self.fixed.is_none() {
            self.pending_reset = false;
        }
    }

    /// Auto exposure of `frame` as `metering` asks.
    fn meter(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::TextureView,
        metering: Metering<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let Some(meter) = self.metering.get(compiler, "auto exposure", || Meter::new) else {
            return;
        };
        meter.upload(queue, metering);
        let group = meter.group(device, frame, &self.exposure_view);
        let size = frame.texture().size();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("auto exposure"),
            timestamp_writes: timing.and_then(|t| t.compute_pass("exposure")),
        });
        pass.set_bind_group(0, &group, &[]);
        pass.set_pipeline(&meter.histogram_pipeline);
        pass.dispatch_workgroups(
            size.width.div_ceil(HISTOGRAM_TILE_SIZE),
            size.height.div_ceil(HISTOGRAM_TILE_SIZE),
            1,
        );
        pass.set_pipeline(&meter.average_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

impl Meter {
    /// Writes `metering`'s settings and, when it changed, its mask.
    fn upload(&mut self, queue: &wgpu::Queue, metering: Metering<'_>) {
        let automatic = metering.automatic;
        let uniform = AutoExposureUniform::new(
            automatic,
            metering.stops,
            metering.delta_time,
            metering.reset,
        );
        crate::counters::write_buffer(queue, &self.settings, 0, bytemuck::bytes_of(&uniform));
        if self.mask_weights != Some(automatic.metering_mask) {
            crate::counters::write_texture(
                queue,
                self.mask.as_image_copy(),
                automatic.metering_mask.weights.as_flattened(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16),
                    rows_per_image: None,
                },
                self.mask.size(),
            );
            self.mask_weights = Some(automatic.metering_mask);
        }
    }

    /// The bind group metering `frame`, made once per view.
    fn group(
        &mut self,
        device: &wgpu::Device,
        frame: &wgpu::TextureView,
        exposure: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        if let Some((_, group)) = self.groups.iter().find(|(view, _)| view == frame) {
            return group.clone();
        }
        let mask = self.mask.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("auto exposure"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(frame),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&mask),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.histogram.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.correction.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(exposure),
                },
            ],
        });
        self.groups.push((frame.clone(), group.clone()));
        group
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
