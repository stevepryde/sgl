//! SGL native continuous temporal antialiasing.
//! See `PROVENANCE.md` and `specs/sgl3d-history/taa.md`.
//!
//! The effect interface and pipeline plumbing derive from DiligentFX
//! `PostProcess/TemporalAntiAliasing` (`f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b`),
//! Copyright 2024-2026 Diligent Graphics LLC, Apache License, Version 2.0
//! (`vendor/DiligentFX/License.txt`). The temporal resolve is grounded in Bevy's
//! `crates/bevy_anti_alias/src/taa/taa.wesl` (`92a29e701a6b0bf8846484c3999c2ba97d90dd06`),
//! MIT OR Apache-2.0 (`LICENSE-bevy.txt`), with Playdead's YCoCg transform
//! (`LICENSE-playdead.txt`) and SGL's component-wise 1.5-sigma clamping.
use crate::post_fx_context::{self, PostFXContext, draw};
use crate::render_technique::{
    InPlace, KeptBindGroups, Pipelines, PostFXRenderTechnique, Resource, create_shader,
};
use crate::screen_space_reflection::PostFxExecutionStatus;
use crate::structures::{CameraAttribs, TemporalAntiAliasingAttribs};
use std::collections::HashMap;
use std::sync::Arc;

/// All images are at the render resolution. Use the same jitter for the
/// depth and colour renders and record it on the context's camera.
pub struct RenderAttributes<'a, 'p> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub device_context: &'a mut wgpu::CommandEncoder,
    pub post_fx_context: &'a PostFXContext,
    /// Linear HDR, filterability optional.
    pub color_buffer_srv: &'a wgpu::TextureView,
    pub depth_buffer_srv: &'a wgpu::TextureView,
    /// XY current minus previous, excluding jitter. Z previous minus
    /// current positive view depth, W positive where Z is valid. A two
    /// channel format supplies only XY.
    pub motion_vectors_srv: &'a wgpu::TextureView,
    /// Up to two single-channel masks of fractional coverage with independent
    /// shading or motion, in the first channel.
    pub responsive_masks: &'a [&'a wgpu::TextureView],
    pub taa_attribs: &'a TemporalAntiAliasingAttribs,
    pub accumulation_buffer_idx: u32,
    pub pass_timestamps: Option<&'a post_fx_context::PassTimestamps<'p>>,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const MAX_MASKS: usize = 2;
const FIXED_BINDINGS: usize = 7;

const FLAG_RESET: u32 = 1;
const FLAG_RIGID_MOTION: u32 = 2;
const FLAG_DEPTH_MOTION: u32 = 4;
const FLAG_REVERSED_DEPTH: u32 = 8;
const FLAG_BACKGROUND_CHANGED: u32 = 16;
const FLAG_CAMERA_MOVED: u32 = 32;

// Four direction numbers for each dimension of the 2D Sobol net. Centre
// each of the 16 strata. This gives the sample set zero first moment and
// exactly one visit to every 4x4 cell, irrespective of its starting phase.
fn jitter(index: u32, [width, height]: [u32; 2]) -> [f32; 2] {
    let mut x = 0;
    let mut y = 0;
    for (bit, direction) in [8, 12, 10, 15].into_iter().enumerate() {
        if index & (1 << bit) != 0 {
            x ^= 8 >> bit;
            y ^= direction;
        }
    }
    let ndc = |bin: u32, side: u32| ((bin as f32 + 0.5) / 8. - 1.) / side as f32;
    [ndc(x, width), ndc(y, height)]
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    motion_and_jitter: [f32; 4],
    jitter_delta_and_size: [f32; 4],
    projection: [f32; 4],
    previous_projection: [f32; 4],
    previous_z: [f32; 4],
    previous_w: [f32; 4],
    flags: [u32; 4],
}

const _: () = assert!(size_of::<Params>() == 112);

fn depth_projection(camera: &CameraAttribs) -> [f32; 4] {
    let m = &camera.m_proj;
    [m[10], m[14], m[11], m[15]]
}

struct History {
    size: [u32; 2],
    frame: u32,
    last: Option<u32>,
    reset: bool,
    // Previous committed `(last, reset)` saved before an unsettled execute so
    // an abandoned render (compile, unsubmitted, or unfinished) restores continuity.
    saved: Option<(Option<u32>, bool)>,
    color: [wgpu::TextureView; 2],
    params: wgpu::Buffer,
    // Each history parity sees opaque or receiver depth this frame
    // and independently either source from the previous frame.
    groups: [KeptBindGroups<8>; MAX_MASKS + 1],
}

impl History {
    fn new(device: &wgpu::Device, [width, height]: [u32; 2]) -> Self {
        let color = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("TAA colour"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        Self {
            size: [width, height],
            frame: 0,
            last: None,
            reset: true,
            saved: None,
            color,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("TAA inputs"),
                size: size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            groups: Default::default(),
        }
    }

    // An unsubmitted frame can be recorded again. Reuse its source parity
    // and its restart decision, even across the wrapping frame counter.
    fn restart(&self) -> bool {
        match self.last {
            None => true,
            Some(i) if self.frame == i => self.reset,
            Some(i) => self.frame != i.wrapping_add(1),
        }
    }

    fn parameters(&self, inputs: &RenderAttributes<'_, '_>) -> Params {
        let context = inputs.post_fx_context;
        let camera = context.get_curr_camera();
        let prev_camera = context.get_prev_camera();
        let [mx, my] = inputs.taa_attribs.motion_scale;
        let [jx, jy] = camera.f2_jitter;
        let [pjx, pjy] = prev_camera.f2_jitter;
        let [width, height] = self.size.map(|s| s as f32);
        let [hw, hh] = [width * 0.5, height * 0.5];
        let transform = context.clip_transform();
        let row = |i| std::array::from_fn(|column| transform[column * 4 + i]);
        let mut flags = 0u32;
        if self.reset {
            flags |= FLAG_RESET;
        }
        if inputs.taa_attribs.rigid_object_motion != 0 {
            flags |= FLAG_RIGID_MOTION;
        }
        if inputs.motion_vectors_srv.texture().format().components() == 4 {
            flags |= FLAG_DEPTH_MOTION;
        }
        if context
            .get_feature_flags()
            .contains(post_fx_context::FeatureFlags::REVERSED_DEPTH)
        {
            flags |= FLAG_REVERSED_DEPTH;
        }
        // Jitter changes the projection's XY offset even with a stationary eye.
        if camera.m_view != prev_camera.m_view
            || camera.m_proj[0] != prev_camera.m_proj[0]
            || camera.m_proj[5] != prev_camera.m_proj[5]
            || depth_projection(camera) != depth_projection(prev_camera)
        {
            flags |= FLAG_CAMERA_MOVED;
        }
        if inputs.taa_attribs.background_changed {
            flags |= FLAG_BACKGROUND_CHANGED;
        }
        Params {
            motion_and_jitter: [mx * hw, -my * hh, jx * hw, -jy * hh],
            jitter_delta_and_size: [(pjx - jx) * hw, -(pjy - jy) * hh, width, height],
            projection: depth_projection(camera),
            previous_projection: depth_projection(prev_camera),
            previous_z: row(2),
            previous_w: row(3),
            flags: [flags, 0, 0, 0],
        }
    }
}

/// One pipeline per input layout. The scene and every accumulation
/// buffer share these pipelines, even across resizes.
pub struct TemporalAntiAliasing {
    resolve: [PostFXRenderTechnique; MAX_MASKS + 1],
    pipelines: Pipelines,
    histories: HashMap<u32, History>,
    point: wgpu::Sampler,
}

impl TemporalAntiAliasing {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            resolve: Default::default(),
            pipelines: Arc::new(InPlace),
            histories: HashMap::new(),
            point: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("TAA depth clamp"),
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }),
        }
    }

    /// Set before requesting pipelines. The default compiles in place.
    pub fn set_pipeline_compiler(&mut self, pipelines: Pipelines) {
        self.pipelines = pipelines;
    }

    /// Select the frame before asking for jitter. Resizing replaces both
    /// histories and all bindings that refer to the previous views.
    pub fn prepare_resources(
        &mut self,
        device: &wgpu::Device,
        context: &PostFXContext,
        index: u32,
    ) {
        let frame = context.get_frame_desc();
        let size = [frame.width, frame.height];
        let h = self
            .histories
            .entry(index)
            .or_insert_with(|| History::new(device, size));
        if h.size != size {
            *h = History::new(device, size);
        }
        h.frame = frame.index;
    }

    /// NDC translation for this frame. Use zero on an explicit camera cut.
    pub fn get_jitter_offset(&self, index: u32) -> [f32; 2] {
        self.histories
            .get(&index)
            .filter(|h| !h.restart())
            .map_or([0.; 2], |h| jitter(h.frame, h.size))
    }

    /// Apply an NDC translation to a column-major projection. Add the
    /// clip W row to X and Y, scaled by the requested offsets.
    pub fn get_jittered_proj_matrix(mut proj: [f32; 16], jitter: [f32; 2]) -> [f32; 16] {
        for column in proj.chunks_exact_mut(4) {
            column[0] += jitter[0] * column[3];
            column[1] += jitter[1] * column[3];
        }
        proj
    }

    /// Request a layout ahead of first use. Only mask presence changes
    /// the set of resources. All layouts run the same algorithm.
    pub fn prepare_responsive_variant(&mut self, device: &wgpu::Device, masks: usize) {
        assert!(masks <= MAX_MASKS, "TAA reads at most two responsive masks");
        let tech = &mut self.resolve[masks];
        if tech.is_initialized_pso() {
            return;
        }
        let vs = create_shader("FullScreenTriangleVS.fx", "FullScreenTriangleVS", &[]);
        let ps = create_shader(
            "TemporalAA.fx",
            "resolve",
            &[("MASKS", ["0", "1", "2"][masks])],
        );
        let resources = [
            (0, Resource::ConstantBuffer),
            (1, Resource::Texture),
            (2, Resource::Texture),
            (3, Resource::DepthTexture),
            (4, Resource::DepthTexture),
            (5, Resource::Texture),
            (6, Resource::Sampler { filtering: false }),
            (7, Resource::Texture),
            (8, Resource::Texture),
        ];
        tech.initialize_pso(
            &*self.pipelines,
            device,
            "TemporalAntiAliasing::ComputeTemporalAccumulation",
            &vs,
            &ps,
            &resources[..FIXED_BINDINGS + masks],
            &[FORMAT],
        );
    }

    /// Commits or discards the last render's frame tracking so an abandoned
    /// render does not break continuity with the last finished frame.
    pub fn settle(&mut self, finished: bool) {
        for h in self.histories.values_mut() {
            if let Some((last, reset)) = h.saved.take()
                && !finished
            {
                h.last = last;
                h.reset = reset;
            }
        }
    }

    /// Resolve once. A compiler that has not supplied the pipeline yet
    /// returns Pending and advances no history. Use the input in that case.
    pub fn execute(&mut self, inputs: &mut RenderAttributes<'_, '_>) -> PostFxExecutionStatus {
        let masks = inputs.responsive_masks.len();
        self.prepare_responsive_variant(inputs.device, masks);
        let tech = &self.resolve[masks];
        let h = self
            .histories
            .get_mut(&inputs.accumulation_buffer_idx)
            .expect("prepare TAA resources before execution");
        if !tech.is_initialized_pso() {
            return PostFxExecutionStatus::Pending;
        }
        if h.saved.is_none() {
            h.saved = Some((h.last, h.reset));
        }
        h.reset = h.restart() || inputs.taa_attribs.reset_accumulation != 0;
        h.last = Some(h.frame);
        inputs
            .queue
            .write_buffer(&h.params, 0, bytemuck::bytes_of(&h.parameters(inputs)));
        let i = (h.frame & 1) as usize;
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let mask = |idx| {
            inputs
                .responsive_masks
                .get(idx)
                .copied()
                .unwrap_or(inputs.color_buffer_srv)
        };
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: h.params.as_entire_binding(),
            },
            texture(1, inputs.color_buffer_srv),
            texture(2, inputs.motion_vectors_srv),
            texture(3, inputs.depth_buffer_srv),
            texture(4, inputs.post_fx_context.get_previous_depth()),
            texture(5, &h.color[1 - i]),
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(&self.point),
            },
            texture(7, mask(0)),
            texture(8, mask(1)),
        ];
        let group = h.groups[masks].get(
            inputs.device,
            tech,
            "TAA",
            &entries[..FIXED_BINDINGS + masks],
        );
        draw(
            inputs.device_context,
            "TemporalAccumulation",
            &[&h.color[i]],
            tech,
            group,
            0..3,
            inputs
                .pass_timestamps
                .and_then(|stamp| stamp("TemporalAccumulation")),
        );
        PostFxExecutionStatus::Ready
    }

    /// Release references to the caller's images while retaining compiled pipelines.
    pub fn forget_inputs(&mut self) {
        for history in self.histories.values_mut() {
            for groups in &mut history.groups {
                groups.clear();
            }
        }
    }

    /// RGB is linear HDR. Alpha is harmonic accumulation confidence.
    pub fn get_accumulated_frame_srv(&self, previous: bool, index: u32) -> &wgpu::TextureView {
        let h = &self.histories[&index];
        &h.color[((h.frame & 1) as usize) ^ usize::from(previous)]
    }
}
