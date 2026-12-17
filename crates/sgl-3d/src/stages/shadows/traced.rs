//! Ray-traced shadows (the architecture's Ray-traced shadows): while
//! hardware ray tracing is in effect and `Settings::ray_traced_shadows` is
//! on, the camera's opaque surfaces take the shadows of the slots' lights
//! from rays through the scene instead of from the maps, as Wicked Engine
//! traces them (2ff1d9e `Postprocess_RTShadow`, wiRenderer.cpp 15498–15880,
//! its resources at 15440–15497): a trace at half the render size, AMD's
//! shadow denoiser over every slot that holds a light (`denoise`), in two
//! filter passes or three as `Settings::ray_traced_shadow_quality` says,
//! where Wicked denoises its first four lights and blends the others
//! temporally alone (D-101), and an upsample into the shadow mask, which
//! the opaque stage's lighting pass reads with the slot table at its group
//! 3. Slot 0
//! is the directional light with the frame's cascades, slots 1 to 15 the
//! eligible local lights selected by coverage and history (`slots`).
//!
//! Reads: the G-buffer's depth, normals, F0 and motion, the camera's lit
//! group 0 (its frame's directional lights and the scene's lights), the
//! scene's group 1 and TLAS, the frame's view and the camera history's
//! last view.
//! Writes: its own tracing targets and history, the shadow mask and the
//! slot table, which it lends to the opaque stage's lighting pass.
//! Honours: the effective ray-traced shadows, on the frames whose rays
//! trace in hardware, and their quality.
//! Timing groups: `ray-traced shadow rays`, `ray-traced shadow tile
//! classification` and `ray-traced shadow filter` (for each word of the
//! slot table that holds a light: three filter dispatches, or two at Low,
//! in one pass, each over the groups its tile classification listed),
//! `ray-traced shadow upsample`.
pub(crate) mod denoise;
pub(crate) mod slots;

use crate::shading::{self, shadow_mask};
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Creation, Creator};
use crate::view::compute_groups::ComputeGroups;
use crate::view::frame::{FrameContext, ShadowMask};
use crate::view::history::{Kept, StageRun};
use crate::view::trace_paths::{TracePaths, TracePipelines};
use std::collections::HashMap;

/// Wicked's `DOWNSAMPLE`: the trace runs at half the render size.
const DOWNSAMPLE: u32 = 2;

/// `TracedParams` in traced_common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inverse_view_projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    previous_view: [[f32; 4]; 4],
    full: [f32; 4],
    reduced: [f32; 4],
    eye: [f32; 4],
    depth_unpack: [f32; 4],
    frame: u32,
    seed: u32,
    depth_motion: u32,
    current: u32,
    jitter_delta: [f32; 2],
    sobol: [u32; 2],
    active_slots: u32,
    active_words: u32,
    directional_light: u32,
    padding: u32,
}

/// Fast linear depth unpack coefficients `(nx, ny, dz, dw)` for `projection`
/// such that `-view_z = (z * nx + ny) / (z * dz + dw)`. Valid for every
/// non-oblique perspective or orthographic projection (including jittered and
/// off-center projections and orthographic near planes behind the camera);
/// returns `[0.0; 4]` for oblique or degenerate projections, which tells the
/// shader to fall back to full `inverse_view_projection` + `view`.
pub(super) fn depth_unpack(projection: glam::Mat4) -> [f32; 4] {
    let r2 = projection.row(2);
    let r3 = projection.row(3);
    if r2.x != 0. || r2.y != 0. || r3.x != 0. || r3.y != 0. {
        return [0.; 4];
    }
    let (nx, ny, dz, dw) = (
        -f64::from(r3.w),
        f64::from(r2.w),
        -f64::from(r3.z),
        f64::from(r2.z),
    );
    let det = f64::from(r2.z) * f64::from(r3.w) - f64::from(r2.w) * f64::from(r3.z);
    if det == 0. || !det.is_finite() {
        return [0.; 4];
    }
    let scale = if dz != 0. {
        dz
    } else if dw != 0. {
        dw
    } else {
        return [0.; 4];
    };
    let out = [
        (nx / scale) as f32,
        (ny / scale) as f32,
        (dz / scale) as f32,
        (dw / scale) as f32,
    ];
    if out.iter().all(|v| v.is_finite()) {
        out
    } else {
        [0.; 4]
    }
}

static COMMON: shading::Module = shading::Module {
    name: "traced_shadows_common",
    source: sgl_post_fx::embed_wgsl!("traced/traced_common.wgsl"),
    deps: &[&shading::SHADOW_MASK_SLOTS],
};
/// The trace: the camera's lit group 0, the scene at group 1 and the
/// stage's own group 3 with the TLAS, composed with the hardware form's
/// query module (`TracePaths`).
pub(crate) static TRACE: shading::Module = shading::Module {
    name: "traced_shadows_trace",
    source: sgl_post_fx::embed_wgsl!("traced/traced_trace.wgsl"),
    deps: &[
        &shading::SCENE_RAY_COSTS,
        &shading::BIND_LIT,
        &shading::GBUFFER,
        &shading::LIGHT_REACH,
        &shading::LIGHT_SURFACE,
        &shading::HASH,
        &shading::SHADOW_MASK_SLOT_KEY,
        &shading::SCENE_RAYS_PREDICATE,
        &COMMON,
    ],
};
/// The entry points the stage's pipelines are created with.
pub(crate) const OBSERVED_ENTRY: &str = "traced_shadow_rays_observed";
pub(crate) const TRACE_ENTRY: &str = "traced_shadow_rays";
pub(crate) const UPSAMPLE_ENTRY: &str = "traced_shadow_upsample";
pub(crate) static UPSAMPLE: shading::Module = shading::Module {
    name: "traced_shadows_upsample",
    source: sgl_post_fx::embed_wgsl!("traced/traced_upsample.wgsl"),
    deps: &[&shading::SHADOW_MASK_SLOTS, &COMMON],
};

fn texture(
    device: &wgpu::Device,
    label: &str,
    [width, height]: [u32; 2],
    layers: u32,
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: (layers > 1).then_some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The stage's targets at one render size: the trace's linear depth at the
/// tracing resolution, the denoiser's, and the mask at the render size.
struct Targets {
    full: [u32; 2],
    reduced: [u32; 2],
    /// Each frame's linear depth at the tracing resolution, a layer of one
    /// texture each: the half the frame writes and the other, last
    /// frame's, which the denoiser's reprojection reads. The trace writes
    /// the pair's layer `Params::current` names through `depth_layers`, so
    /// its group binds the same view every frame (AR-14); the passes after
    /// it read a layer each.
    depth: [wgpu::TextureView; 2],
    depth_layers: wgpu::TextureView,
    mask: wgpu::TextureView,
    /// The denoiser's.
    denoise: denoise::Targets,
}

impl Targets {
    fn new(device: &wgpu::Device, full: [u32; 2]) -> Self {
        let reduced = full.map(|side| side.div_ceil(DOWNSAMPLE).max(1));
        let depth_layers = texture(
            device,
            "ray-traced shadow depth",
            reduced,
            2,
            wgpu::TextureFormat::R32Float,
        );
        Self {
            full,
            reduced,
            depth: [0, 1].map(|layer| {
                depth_layers
                    .texture()
                    .create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
            }),
            depth_layers,
            mask: texture(
                device,
                "ray-traced shadow mask",
                full,
                shadow_mask::LAYERS,
                shadow_mask::FORMAT,
            ),
            denoise: denoise::Targets::new(device, reduced),
        }
    }
}

/// A compute pass with its group 0s: one for each half of the history
/// pair, and for the denoiser's, each word's. Its program writes every
/// workgroup variable it reads before reading it (the upsample declares
/// none), so it is created without WGSL's zero-initialisation of workgroup
/// memory, which cost each of the denoiser's 8×8 groups as much as its
/// filtering (D-146).
struct Pass {
    pipeline: wgpu::ComputePipeline,
    groups: Vec<CachedGroup>,
}

impl Pass {
    /// The pass `entry` of `module`, its pipeline constants `constants`,
    /// with `groups` group 0s.
    fn new(
        creator: &Creator<'_>,
        module: &'static shading::Module,
        entry: &str,
        constants: &[(&str, f64)],
        groups: usize,
    ) -> Creation<Self> {
        let shader = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[module]).into()),
            });
        let pipeline = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        });
        // Its groups' layout is the pipeline's, so they are made once it is.
        pipeline.map(move |pipeline| Self {
            groups: (0..groups)
                .map(|_| CachedGroup::new(pipeline.get_bind_group_layout(0)))
                .collect(),
            pipeline,
        })
    }
}

/// The upsample's single-layer (word 0 alone) and multi-layer pipelines,
/// sharing one explicit bind group layout and one pair of cached groups so
/// switching layer counts creates neither pipelines nor bind groups (AR-14).
struct Upsample {
    one: wgpu::ComputePipeline,
    all: wgpu::ComputePipeline,
    groups: [CachedGroup; 2],
}

impl Upsample {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sampled = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ray-traced shadow upsample"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    sampled(wgpu::TextureSampleType::Float { filterable: false }),
                ),
                entry(2, sampled(wgpu::TextureSampleType::Depth)),
                entry(3, uniform),
                entry(
                    4,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: shadow_mask::FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                ),
                entry(5, uniform),
                entry(
                    6,
                    sampled(wgpu::TextureSampleType::Float { filterable: false }),
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ray-traced shadow upsample"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(UPSAMPLE_ENTRY),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&UPSAMPLE]).into()),
        });
        let make = |label, single_layer: bool| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(UPSAMPLE_ENTRY),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("upsample_single_layer", f64::from(u8::from(single_layer)))],
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            })
        };
        let one = make("ray-traced shadow upsample (single layer)", true);
        let all = make("ray-traced shadow upsample", false);
        one.zip(all).map(move |(one, all)| Self {
            one,
            all,
            groups: [
                CachedGroup::new(bind_group_layout.clone()),
                CachedGroup::new(bind_group_layout),
            ],
        })
    }
}

/// The ray-traced shadow stage. Owns its pipelines, targets (reallocated
/// when the render size changes, and let go `denoise::IDLE_FRAMES` frames
/// after it last ran), slot table and history, which continues across
/// consecutive frames it runs in.
pub(crate) struct TracedShadows {
    /// The trace's programs, with its group 3.
    paths: TracePaths,
    /// The trace's pipelines for each program a frame's rays took: `[all, directional_only]`.
    trace: TracePipelines<(), [wgpu::ComputePipeline; 2]>,
    upsample: Compiled<Upsample>,
    /// AMD's shadow denoiser over the slots that hold a light.
    denoiser: denoise::Denoiser,
    params: wgpu::Buffer,
    /// The slot table, which the lighting pass reads too.
    slot_table: wgpu::Buffer,
    /// The last frame's slot table, the half of each history pair it
    /// wrote, and whether the stage ran in it.
    table: shadow_mask::ShadowMaskSlots,
    written: usize,
    ran: bool,
    targets: Option<Targets>,
    /// The frames since it last ran.
    idle: u32,
    /// The history as the last finished frame left it.
    history: Kept<TracedKept>,
    /// The frame's slot lights' storage, lent for each frame
    /// (`take_slot_lights`) and given back, so a frame fills it without
    /// allocating (AR-14).
    slot_lights: slots::SlotLights,
}

/// What the ray-traced shadow stage keeps to describe its history: the
/// run (frames since it last restarted, and the half of each history pair
/// the frame writes), the slots' lights, and the seed that turns the rays'
/// draws on the lights each frame the stage runs.
#[derive(Clone)]
struct TracedKept {
    run: StageRun,
    slots: slots::Slots,
    seed: u32,
}

impl TracedShadows {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.paths.forget_inputs();
        if let Some(upsample) = self.upsample.ready_mut() {
            upsample.groups.iter_mut().for_each(CachedGroup::forget);
        }
        self.denoiser.forget_groups();
    }

    /// `lit` and `scene` are group 0's lit layout and group 1's. Its
    /// targets are made in the first frame it runs.
    pub fn new(
        device: &wgpu::Device,
        lit: &shading::bind::LitLayout,
        scene: &wgpu::BindGroupLayout,
    ) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let sampled = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        let entries = [
            entry(0, sampled(wgpu::TextureSampleType::Depth)),
            entry(1, sampled(unfilterable)),
            entry(2, sampled(unfilterable)),
            entry(3, uniform),
            entry(4, uniform),
            entry(
                5,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::R32Float,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                },
            ),
            entry(
                6,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba32Uint,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                },
            ),
            entry(7, storage(denoise::NORMAL_FORMAT)),
        ];
        let uniform_buffer = |label, size| {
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
            paths: TracePaths::new("ray-traced shadow rays", &TRACE, &entries, lit, scene),
            trace: HashMap::new(),
            upsample: Compiled::default(),
            denoiser: denoise::Denoiser::default(),
            params: uniform_buffer(
                "ray-traced shadow parameters",
                std::mem::size_of::<Params>() as u64,
            ),
            slot_table: uniform_buffer(
                "ray-traced shadow slots",
                std::mem::size_of::<shadow_mask::ShadowMaskSlots>() as u64,
            ),
            table: shadow_mask::ShadowMaskSlots::new(
                [shadow_mask::SHADOW_MASK_EMPTY; shadow_mask::RT_SHADOW_LIGHTS],
                0,
            ),
            written: 0,
            ran: false,
            targets: None,
            idle: 0,
            history: Kept::default(),
            slot_lights: slots::SlotLights::default(),
        }
    }

    /// The slot lights' storage for a frame to fill
    /// (`SlotLights::fill`), which it gives back with `keep_slot_lights`
    /// once its stages have read them.
    pub fn take_slot_lights(&mut self) -> slots::SlotLights {
        std::mem::take(&mut self.slot_lights)
    }

    /// Takes back the storage `take_slot_lights` lent.
    pub fn keep_slot_lights(&mut self, lights: slots::SlotLights) {
        self.slot_lights = lights;
    }

    /// Counts a frame in which it does not run, and so no word holds a
    /// light: each word's targets go once it has held none for
    /// `denoise::IDLE_FRAMES` frames, and the stage's own with every group
    /// that binds them once it has not run for as many, so that a view
    /// that has stopped tracing holds none of its memory (#1019); the next
    /// frame that runs it makes them again, a restart (S-2, S-3).
    fn idle(&mut self) {
        let Some(targets) = self.targets.as_mut() else {
            return;
        };
        self.idle = self.idle.saturating_add(1);
        if self.idle >= denoise::IDLE_FRAMES {
            self.targets = None;
            self.forget_inputs();
            return;
        }
        for word in 0..denoise::WORDS {
            if targets.denoise.idle(word) {
                self.denoiser.forget_word(word);
            }
        }
    }

    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }

    /// Traces, denoises and upsamples the shadows of the frame's slots: slot
    /// 0 the directional light with the frame's cascades, the others the
    /// eligible local lights, best first (`lights`). Returns the
    /// mask and slot table for the lighting pass; none where the stage does
    /// not run (`Effective::ray_traced_shadows`), a frame whose rays do not
    /// trace in hardware or whose slots hold no light.
    pub fn encode<'s>(
        &'s mut self,
        ctx: &mut FrameContext<'_>,
        lights: &slots::SlotLights,
    ) -> Option<ShadowMask<'s>> {
        self.ran = false;
        let Some(hardware) = ctx
            .hardware_rays
            .filter(|_| ctx.effective.ray_traced_shadows)
        else {
            self.idle();
            return None;
        };
        self.idle = 0;
        let size = ctx.sizes.render;
        let resized = self.targets.as_ref().is_none_or(|t| t.full != size);
        if resized {
            self.targets = Some(Targets::new(ctx.device, size));
            self.denoiser.forget_groups();
            self.history.forget();
        }
        // History continues from the last finished frame where the stage
        // ran (F-4, S-25), as the world-space reflection denoiser's does,
        // whatever its quality, which changes only how many filter passes
        // follow the history's. The slots and the seed continue from that
        // frame too, so a frame rendered again assigns and draws as it did.
        let history = ctx.history;
        let quality = ctx.effective.ray_traced_shadow_quality;
        let last = self.history.last();
        let run = StageRun::after(last.map(|last| &last.run), history.valid);
        let mut slots = last.map(|last| last.slots.clone()).unwrap_or_default();
        let seed = history.noise(last.map_or(0, |last| last.seed.wrapping_add(1)));
        let table = slots.assign(lights.directional, &lights.local);
        self.history.leave(TracedKept { run, slots, seed });
        self.table = table;
        let denoiser = self.denoiser.prepare(ctx.compiler, quality);
        crate::counters::write_buffer(ctx.queue, &self.slot_table, 0, bytemuck::bytes_of(&table));
        let targets = self.targets.as_mut().unwrap();
        // The words that hold a light, each with its chain's shape; a word
        // that has held none for `denoise::IDLE_FRAMES` frames lets go of
        // its targets, and its chains of the groups that bind them.
        let words = table
            .lights
            .map(|lights| denoise::Shape::of(quality, lights));
        for (word, shape) in words.iter().enumerate() {
            if shape.is_some() {
                targets.denoise.hold(ctx.device, word);
            } else if targets.denoise.idle(word) {
                self.denoiser.forget_word(word);
            }
        }
        let targets = &*targets;
        let [width, height] = targets.full.map(|side| side as f32);
        let [reduced_width, reduced_height] = targets.reduced.map(|side| side as f32);
        let view = &ctx.values.view;
        // The last submitted frame's camera, this frame's after a restart.
        let previous_camera = history.previous_camera.unwrap_or(history.camera);
        let previous_view = previous_camera.view;
        // Previous-minus-current raster jitter in +y-down UV space, matching
        // AO and SSIL: maps this frame's jittered surface sample to where it
        // landed in the previous frame's jittered depth buffer.
        let jitter_delta = [
            (previous_camera.jitter[0] - history.camera.jitter[0]) * 0.5,
            (history.camera.jitter[1] - previous_camera.jitter[1]) * 0.5,
        ];
        let eye = ctx.input.camera.eye;
        // The G-buffer's depth motion is the change of clip w, the view
        // depth where the projection's w row is (0, 0, -1, 0), a
        // perspective projection, whose view rays meet at the eye.
        let depth_motion = ctx.input.camera.projection.row(3) == glam::Vec4::new(0., 0., -1., 0.);
        let mut active_slots = 0u32;
        let mut active_words = 0u32;
        for (word, layer) in table.lights.iter().enumerate() {
            let mut word_active = false;
            for (channel, &key) in layer.iter().enumerate() {
                if key != shadow_mask::SHADOW_MASK_EMPTY {
                    active_slots |= 1u32 << (word * 4 + channel);
                    word_active = true;
                }
            }
            if word_active {
                active_words |= 1u32 << word;
            }
        }
        let directional_only =
            active_slots == 1 && table.lights[0][0] == shadow_mask::SHADOW_MASK_DIRECTIONAL;
        let single_layer = active_words == 1;
        let directional_light =
            ctx.values
                .frame
                .directional_lights
                .iter()
                .position(|light| (light.flags & shading::uniforms::DIRECTIONAL_LIGHT_SHADOW) != 0)
                .unwrap_or(ctx.values.frame.directional_lights.len()) as u32;
        crate::counters::write_buffer(
            ctx.queue,
            &self.params,
            0,
            bytemuck::bytes_of(&Params {
                inverse_view_projection: view.inverse_view_projection,
                view: view.view,
                previous_view: previous_view.to_cols_array_2d(),
                full: [width, height, 1. / width, 1. / height],
                reduced: [
                    reduced_width,
                    reduced_height,
                    1. / reduced_width,
                    1. / reduced_height,
                ],
                eye: [eye.x, eye.y, eye.z, 1.],
                depth_unpack: depth_unpack(ctx.input.camera.projection),
                frame: run.count,
                seed,
                depth_motion: u32::from(depth_motion),
                current: run.current as u32,
                jitter_delta,
                sobol: crate::view::sequence::sobol2(seed),
                active_slots,
                active_words,
                directional_light,
                padding: 0,
            }),
        );
        let current = run.current;
        let previous = 1 - current;
        let shared = ctx.targets;
        let resource = wgpu::BindingResource::TextureView;
        // The trace's pipelines for the frame's program (general and
        // directional-only), made through `TracePaths::pipeline`, so that a
        // candidate program that fails falls the device back to the baseline
        // before the group is made.
        #[cfg(feature = "diagnostics")]
        self.paths.observe(
            ctx.effective.ray_observation,
            ctx.effective.ray_observation && ctx.ray_frames.ready(ctx.compiler),
        );
        let form = self.paths.pipeline(
            (ctx.device, ctx.compiler),
            Some(hardware),
            (&mut self.trace, ()),
            "ray-traced shadow rays",
            |creator: &Creator<'_>, shader, layout, observed| {
                let make = |label, dir_only: bool| {
                    creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: Some(layout),
                        module: shader,
                        entry_point: Some(if observed {
                            OBSERVED_ENTRY
                        } else {
                            TRACE_ENTRY
                        }),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &[
                                ("ray_observation_enabled", f64::from(observed)),
                                ("trace_directional_only", f64::from(u8::from(dir_only))),
                            ],
                            zero_initialize_workgroup_memory: observed,
                        },
                        cache: None,
                    })
                };
                Creation::array([
                    make("ray-traced shadow rays", false),
                    make("ray-traced shadow rays (directional)", true),
                ])
            },
        );
        let upsample = self
            .upsample
            .get(ctx.compiler, "ray-traced shadow upsample", || Upsample::new);
        // Every program is asked for before a planning pass that lacks one
        // leaves the stage's commands out: the lighting pass still takes
        // the mask, whose pipeline it selects.
        let (Some(form), Some(upsample), true) = (form, upsample, denoiser) else {
            return Some(ShadowMask {
                mask: &targets.mask,
                slots: &self.slot_table,
            });
        };
        let groups = [
            targets.reduced[0].div_ceil(8),
            targets.reduced[1].div_ceil(4),
        ];
        #[cfg(feature = "diagnostics")]
        if form.observed {
            self.paths.prepare_costs(
                ctx.device,
                ctx.ray_frames.pipeline(),
                0,
                groups[0] * groups[1],
                1,
            );
        }
        let trace_group = self.paths.group(
            ctx.device,
            Some(hardware),
            &[
                (0, resource(&shared.depth)),
                (1, resource(&shared.normal)),
                (2, resource(&shared.f0)),
                (3, self.params.as_entire_binding()),
                (4, self.slot_table.as_entire_binding()),
                (5, resource(&targets.depth_layers)),
                (6, resource(&targets.denoise.tiles)),
                (7, resource(&targets.denoise.normal)),
            ],
        );
        // The rays, each word's denoise and the upsample, with no encoder
        // command between them; the denoiser's filter passes over the
        // groups its tile classifications list, from none.
        targets.denoise.empty_filter_lists(ctx.queue);
        let mut passes = ComputeGroups::new(ctx.encoder, ctx.timing, "ray-traced shadows");
        {
            let pass = passes.group("ray-traced shadow rays");
            let pipelines = self.trace[&((), form)]
                .ready()
                .expect("the trace's pipeline was made above");
            pass.set_pipeline(&pipelines[usize::from(directional_only)]);
            pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
            pass.set_bind_group(1, &ctx.scene.scene_group, &[]);
            if let Some(maps) = ctx.scene.materials.ray_maps() {
                pass.set_bind_group(2, maps, &[]);
            }
            pass.set_bind_group(3, trace_group, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        }
        // Each word of the slot table that holds a light, its own chain;
        // a word that holds none is read by nothing, and a light that
        // takes one of its slots restarts it.
        let inputs = denoise::Inputs {
            depth: &shared.depth,
            motion: &shared.motion,
            half_depth: &targets.depth[current],
            previous_depth: &targets.depth[previous],
            params: &self.params,
            slot_table: &self.slot_table,
            current,
        };
        for (word, shape) in words.into_iter().enumerate() {
            if let Some(shape) = shape {
                self.denoiser.encode(
                    ctx.device,
                    &mut passes,
                    (word, shape),
                    &targets.denoise,
                    &inputs,
                );
            }
        }
        let upsample_group = upsample.groups[current].get(
            ctx.device,
            "ray-traced shadow upsample",
            &[
                (0, targets.denoise.denoised.as_entire_binding()),
                (1, resource(&targets.depth[current])),
                (2, resource(&shared.depth)),
                (3, self.params.as_entire_binding()),
                (4, resource(&targets.mask)),
                (5, self.slot_table.as_entire_binding()),
                (6, resource(&targets.denoise.normal)),
            ],
        );
        {
            let pass = passes.group("ray-traced shadow upsample");
            pass.set_pipeline(if single_layer {
                &upsample.one
            } else {
                &upsample.all
            });
            pass.set_bind_group(0, upsample_group, &[]);
            pass.dispatch_workgroups(targets.full[0].div_ceil(8), targets.full[1].div_ceil(8), 1);
        }
        drop(passes);
        #[cfg(feature = "diagnostics")]
        if let Some(costs) = self.paths.costs(0) {
            ctx.ray_frames.reduce(
                ctx.device,
                ctx.encoder,
                costs,
                |frame| &mut frame.shadows,
                |pass| pass.dispatch_workgroups(groups[0], groups[1], 1),
            );
        }
        self.written = current;
        self.ran = true;
        Some(ShadowMask {
            mask: &targets.mask,
            slots: &self.slot_table,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl TracedShadows {
    /// The last frame's shadow mask and slot table, where the stage ran.
    pub fn last(&self) -> Option<(&wgpu::TextureView, shadow_mask::ShadowMaskSlots)> {
        let targets = self.targets.as_ref().filter(|_| self.ran)?;
        Some((&targets.mask, self.table))
    }

    /// Word `word`'s denoiser moments the last frame wrote, where the
    /// stage ran and the word has held a light.
    pub fn last_moments(&self, word: usize) -> Option<&wgpu::TextureView> {
        let targets = self.targets.as_ref().filter(|_| self.ran)?;
        targets.denoise.moments(word, self.written)
    }

    /// The trace's hits the last frame wrote, where the stage ran: each
    /// 8×4 tile's mask of the tracing texels whose ray toward each slot's
    /// light was clear, a layer a word.
    pub fn last_hits(&self) -> Option<&wgpu::TextureView> {
        let targets = self.targets.as_ref().filter(|_| self.ran)?;
        Some(&targets.denoise.tiles)
    }

    /// Every bind group the stage keeps: the trace's, the upsample's and
    /// the denoiser's chains'.
    pub fn cached_groups(&self) -> Vec<wgpu::BindGroup> {
        let upsample = self
            .upsample
            .ready()
            .into_iter()
            .flat_map(|pass| &pass.groups);
        self.paths
            .cached_groups()
            .chain(upsample.filter_map(CachedGroup::cached))
            .chain(self.denoiser.cached_groups())
            .cloned()
            .collect()
    }
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 1] {
    [crate::shading::layout_tests::mirror!(
        "traced_shadows_upsample",
        "TracedParams",
        Params,
        [
            inverse_view_projection,
            view,
            previous_view,
            full,
            reduced,
            eye,
            depth_unpack,
            frame,
            seed,
            depth_motion,
            current,
            jitter_delta,
            sobol,
            active_slots,
            active_words,
            directional_light,
            padding
        ]
    )]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
