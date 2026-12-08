//! Screen probes: the camera's opaque surfaces' indirect diffuse light at
//! `DynamicGiQuality::Ultra`, in place of the dynamic GI volume's sample at
//! each pixel (D-167, D-168). A lattice of probes, one a tile of 16 pixels or more
//! (`tile`), each on the surface under its pixel, traces the scene's ray
//! source over an 8×8 equal-area octahedral map of world directions
//! (`basis`), a hit shaded as the dynamic GI probes' hits are, so the
//! volume's cascades carry every bounce past the first; each probe keeps
//! its radiance across frames, shares it with the probes beside it on its
//! surface and sums it to its irradiance over the normals about its own,
//! the volume's light standing for the directions it holds no ray for;
//! each pixel takes its irradiance from the four probes about it and
//! accumulates it. It ports
//! the screen probes of AMD FidelityFX Brixelizer GI (`screen_probes/`'s
//! shaders name what each takes and changes) over SGL3D's ray source and
//! dynamic GI volume in place of Brixelizer's distance field and brick
//! cache. Every probe ray is a world ray: nothing reads the last frame's
//! picture, so nothing on screen lights itself and nothing changes as it
//! leaves the view.
//!
//! Placement: after the opaque stage, whose depth, normals, lit flags and
//! motion it reads before the receiver pass draws over the motion, and
//! before source completion, which adds its light.
//!
//! Reads: the opaque depth, the G-buffer's normals, F0 (the lit flag) and
//! motion, the dynamic GI volume's lit group 0 as the frame's update left
//! it, the scene's group 1 (the ray source), the camera and its history.
//! Writes: its own targets; `output` lends the frame's light to source
//! completion.
//! Honours: `Effective::screen_probes` (the view makes the stage while it
//! holds and drops it otherwise).
//! Timing groups: `screen probe placement`, `screen probe rays`, `screen
//! probe integration`, `screen probe filter`, `screen probe projection`,
//! `screen probe gather`.
//! History (SP-1 to SP-5, specs/sgl3d-history.md): each probe's radiance
//! and header, and each pixel's light, depth and frame count, a pair of
//! each, continued from the view's last finished frame where the stage ran
//! in it at this size; the probes' positions are kept in that frame's
//! render origin and translated to this one's.
use crate::shading;
use crate::shading::RayQueryForm;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::frame::{FrameContext, HardwareRays};
use crate::view::history::{Kept, StageRun};
use crate::view::pipelines::{LitConstants, PipelineSpecialisations};
use crate::view::targets::ScreenProbeLight;
use crate::view::trace_paths::{TracePaths, TracePipelines};
use glam::DVec3;
use std::collections::HashMap;

pub(crate) mod basis;

/// The least side of a tile in pixels.
const LEAST_TILE: u32 = 16;
/// The rays the budget holds for every probe each frame:
/// `SCREEN_PROBE_LEAST_RAYS`.
const LEAST_RAYS: u32 = 3;
/// A probe's irradiance map's side in texels: `SCREEN_PROBE_MAP_SIDE`.
const MAP_SIDE: u32 = 3;
/// The rays a frame's probes trace at most (`ScreenProbeParams::budget`):
/// what `DynamicGiQuality::High`'s volumes trace.
pub(crate) const SCREEN_PROBE_RAY_BUDGET: u32 = 32_768;

/// The lattice's size in tiles of `tile` pixels a side over a picture of
/// `size`: a tile for each of the lattice's points across the picture, the
/// one before it and the one past it (`screen_probe_lattice_pixel`).
fn lattice_tiles(size: [u32; 2], tile: u32) -> [u32; 2] {
    size.map(|side| side.div_ceil(tile) + 2)
}

/// A tile's side in pixels at the render size `size`
/// (`ScreenProbeParams::tile`): the least, from `LEAST_TILE` on, whose
/// lattice leaves each of its probes `LEAST_RAYS` rays of
/// `SCREEN_PROBE_RAY_BUDGET`, so a probe's texels are traced again as often
/// at every render size (16 to 1920×1080, 20 at 2560×1600, 29 at
/// 3840×2160); a lattice of three tiles a side, which every size comes to,
/// always does.
fn tile(size: [u32; 2]) -> u32 {
    let mut tile = LEAST_TILE;
    while lattice_tiles(size, tile)
        .iter()
        .map(|&tiles| u64::from(tiles))
        .product::<u64>()
        * u64::from(LEAST_RAYS)
        > u64::from(SCREEN_PROBE_RAY_BUDGET)
    {
        tile += 1;
    }
    tile
}

/// What the stage's passes share.
pub(crate) static COMMON: shading::Module = shading::Module {
    name: "screen_probes_integrate",
    source: sgl_post_fx::embed_wgsl!("screen_probes/common.wgsl"),
    deps: &[&shading::GBUFFER, &shading::HASH],
};
/// The placement, at the stage's own group 0.
pub(crate) static PLACE: shading::Module = shading::Module {
    name: "screen_probes_place",
    source: sgl_post_fx::embed_wgsl!("screen_probes/place.wgsl"),
    deps: &[&COMMON],
};
/// The trace: the dynamic GI volume's lit group 0 of the Extended binding
/// tier, the scene's group 1 and the stage's own group 3.
pub(crate) static TRACE: shading::Module = shading::Module {
    name: "screen_probes_trace",
    source: sgl_post_fx::embed_wgsl!("screen_probes/trace.wgsl"),
    deps: &[
        &shading::tiers::BIND_LIT_EXTENDED,
        &shading::SURFACE_RAY,
        &shading::SHADOW_MASK_NONE,
        &shading::CONTACT_SHADOW_NONE,
        &COMMON,
    ],
};
/// The integration, the filter, the projection and the gather, each at the
/// stage's own group 0.
pub(crate) static INTEGRATE: shading::Module = shading::Module {
    name: "screen_probes_integrate",
    source: sgl_post_fx::embed_wgsl!("screen_probes/integrate.wgsl"),
    deps: &[&COMMON],
};
pub(crate) static FILTER: shading::Module = shading::Module {
    name: "screen_probes_filter",
    source: sgl_post_fx::embed_wgsl!("screen_probes/filter.wgsl"),
    deps: &[&COMMON],
};
pub(crate) static PROJECT: shading::Module = shading::Module {
    name: "screen_probes_project",
    source: sgl_post_fx::embed_wgsl!("screen_probes/project.wgsl"),
    deps: &[&COMMON],
};
pub(crate) static GATHER: shading::Module = shading::Module {
    name: "screen_probes_gather",
    source: sgl_post_fx::embed_wgsl!("screen_probes/gather.wgsl"),
    deps: &[&COMMON],
};
/// The entry points the passes' pipelines are created with.
pub(crate) const PLACE_ENTRY: &str = "place";
pub(crate) const TRACE_ENTRY: &str = "trace";
pub(crate) const INTEGRATE_ENTRY: &str = "integrate";
pub(crate) const FILTER_ENTRY: &str = "share";
pub(crate) const PROJECT_ENTRY: &str = "project";
pub(crate) const GATHER_ENTRY: &str = "gather";

/// `ScreenProbeParams` in common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inverse_view_projection: [[f32; 4]; 4],
    size: [u32; 2],
    tiles: [u32; 2],
    lattice: [u32; 2],
    previous_lattice: [u32; 2],
    jitter_delta: [f32; 2],
    depth_unpack: [f32; 2],
    shift: [f32; 3],
    run: u32,
    eye: [f32; 3],
    tile: u32,
    serial: u32,
    budget: u32,
    fresh: u32,
    kept: u32,
}
/// Where the placement's counts lie in the parameters, which the trace
/// reads them from: `fresh`, then `kept`.
const PARAMS_COUNTS: wgpu::BufferAddress = std::mem::offset_of!(Params, fresh) as u64;
const COUNTS_SIZE: wgpu::BufferAddress = 8;

/// `ScreenProbeBasis` in common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Basis {
    directions: [[f32; 4]; basis::TEXELS * basis::COSINE_SAMPLES],
}

/// The lattice's offset in pixels on frame `count` of the stage's run, each
/// below `tile`, a tile's side: the R2 sequence (Roberts 2018, "The
/// Unreasonable Effectiveness of Quasirandom Sequences"), which fills a
/// tile evenly however many frames a pixel accumulates.
fn lattice(count: u32, tile: u32) -> [u32; 2] {
    const STEPS: [f64; 2] = [0.754_877_666_246_693, 0.569_840_290_998_053];
    STEPS.map(|step| ((0.5 + step * f64::from(count)).fract() * f64::from(tile)) as u32)
}

struct Targets {
    size: [u32; 2],
    /// A tile's side in pixels (`tile`) and the lattice's size in tiles.
    tile: u32,
    tiles: [u32; 2],
    /// Each probe's header, a pair (`screen_probe_unpack`), and where it lay
    /// among the last frame's probes.
    position: [wgpu::TextureView; 2],
    normal: [wgpu::TextureView; 2],
    source: wgpu::TextureView,
    /// The frame's rays, and each probe's radiance, a pair.
    rays: wgpu::TextureView,
    radiance: [wgpu::TextureView; 2],
    /// Each probe's light from the dynamic GI volume and the frame's
    /// ambient, which the trace writes.
    fallback: wgpu::TextureView,
    /// The frame's radiance as the filter shares it between probes: the
    /// frame's alone, never a history.
    filtered: wgpu::TextureView,
    /// Each probe's irradiance map (`SCREEN_PROBE_MAP_SIDE`).
    map: wgpu::TextureView,
    /// Each pixel's light, the stage's output, and its depth and frame
    /// count, a pair of each.
    light: [wgpu::TextureView; 2],
    state: [wgpu::TextureView; 2],
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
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
            // Read back by the tests, as the world-space reflections' are.
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

const FLOAT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const HALF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const RAYS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;
const STATE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let size = size.map(|side| side.max(1));
        let tile = tile(size);
        let tiles = lattice_tiles(size, tile);
        let side = basis::SIDE as u32;
        let atlas = tiles.map(|tiles| tiles * side);
        let pair = |label, size, format| [0, 1].map(|_| texture(device, label, size, format));
        Self {
            size,
            tile,
            tiles,
            position: pair("screen probe positions", tiles, FLOAT_FORMAT),
            normal: pair("screen probe normals", tiles, HALF_FORMAT),
            source: texture(device, "screen probe sources", tiles, FLOAT_FORMAT),
            rays: texture(device, "screen probe rays", atlas, RAYS_FORMAT),
            radiance: pair("screen probe radiance", atlas, HALF_FORMAT),
            fallback: texture(device, "screen probe volume light", tiles, HALF_FORMAT),
            filtered: texture(device, "screen probe filtered radiance", atlas, HALF_FORMAT),
            map: texture(
                device,
                "screen probe irradiance",
                tiles.map(|tiles| tiles * MAP_SIDE),
                HALF_FORMAT,
            ),
            light: pair("screen probe light", size, HALF_FORMAT),
            state: pair("screen probe pixel state", size, STATE_FORMAT),
        }
    }
}

/// A pass with its group 0, one for each half of the history pairs the
/// frame writes.
struct Pass {
    pipeline: wgpu::ComputePipeline,
    groups: [CachedGroup; 2],
}

/// The placement's, the integration's, the filter's, the projection's and
/// the gather's programs, which compile apart from the trace's.
struct Programs {
    place: Pass,
    integrate: Pass,
    filter: Pass,
    project: Pass,
    gather: Pass,
}

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}
fn uniform() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
fn sampled(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}
/// A float target read texel by texel.
fn float() -> wgpu::BindingType {
    sampled(wgpu::TextureSampleType::Float { filterable: false })
}
fn written(format: wgpu::TextureFormat) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let depth = || sampled(wgpu::TextureSampleType::Depth);
        let words = || sampled(wgpu::TextureSampleType::Uint);
        let pass = |label: &'static str,
                    root: &'static shading::Module,
                    entry_point: &'static str,
                    entries: &[wgpu::BindGroupLayoutEntry]| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[root]).into()),
            });
            let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            creator
                .compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
                .map(move |pipeline| Pass {
                    pipeline,
                    groups: [0, 1].map(|_| CachedGroup::new(group.clone())),
                })
        };
        let place = pass(
            "screen probe placement",
            &PLACE,
            PLACE_ENTRY,
            &[
                entry(0, uniform()),
                entry(1, depth()),
                entry(2, float()),
                entry(3, float()),
                entry(4, float()),
                entry(5, float()),
                entry(6, float()),
                entry(7, written(FLOAT_FORMAT)),
                entry(8, written(HALF_FORMAT)),
                entry(9, written(FLOAT_FORMAT)),
                entry(
                    10,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        );
        let integrate = pass(
            "screen probe integration",
            &INTEGRATE,
            INTEGRATE_ENTRY,
            &[
                entry(0, uniform()),
                entry(1, float()),
                entry(2, float()),
                entry(3, float()),
                entry(4, float()),
                entry(5, float()),
                entry(6, float()),
                entry(7, words()),
                entry(8, written(HALF_FORMAT)),
            ],
        );
        let filter = pass(
            "screen probe filter",
            &FILTER,
            FILTER_ENTRY,
            &[
                entry(0, uniform()),
                entry(1, float()),
                entry(2, float()),
                entry(3, float()),
                entry(4, written(HALF_FORMAT)),
            ],
        );
        let project = pass(
            "screen probe projection",
            &PROJECT,
            PROJECT_ENTRY,
            &[
                entry(0, uniform()),
                entry(1, uniform()),
                entry(2, float()),
                entry(3, float()),
                entry(4, float()),
                entry(5, written(HALF_FORMAT)),
                entry(6, float()),
            ],
        );
        let gather = pass(
            "screen probe gather",
            &GATHER,
            GATHER_ENTRY,
            &[
                entry(0, uniform()),
                entry(1, depth()),
                entry(2, float()),
                entry(3, float()),
                entry(4, float()),
                entry(5, float()),
                entry(6, float()),
                entry(
                    7,
                    sampled(wgpu::TextureSampleType::Float { filterable: true }),
                ),
                entry(8, float()),
                entry(9, words()),
                entry(10, written(HALF_FORMAT)),
                entry(11, written(STATE_FORMAT)),
                entry(
                    12,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
            ],
        );
        Creation::array([place, integrate, filter, project, gather]).map(
            |[place, integrate, filter, project, gather]| Self {
                place,
                integrate,
                filter,
                project,
                gather,
            },
        )
    }
}

/// What the stage keeps of its history as a finished frame left it: its
/// run, the lattice's offset its probes stand on and the render origin
/// their positions are in.
#[derive(Clone, Copy)]
struct State {
    run: StageRun,
    lattice: [u32; 2],
    origin: DVec3,
}

/// The screen probes of one view. Owns its pipelines and their groups, its
/// targets (reallocated when the render size changes) and its history,
/// which continues across consecutive finished frames.
pub(crate) struct ScreenProbes {
    /// The trace's programs for each path its rays take, with its own
    /// bindings at group 3, and its pipelines for each set of lit constants
    /// and path.
    paths: TracePaths,
    trace: TracePipelines<LitConstants>,
    specialisations: PipelineSpecialisations<LitConstants>,
    /// The other passes' programs.
    programs: Compiled<Programs>,
    params: wgpu::Buffer,
    basis: wgpu::Buffer,
    /// Reads a probe's irradiance map bilinearly.
    sampler: wgpu::Sampler,
    /// The placement's counts (`ScreenProbeCounts`).
    counts: wgpu::Buffer,
    targets: Targets,
    history: Kept<State>,
    /// The rays a frame traces at most: `SCREEN_PROBE_RAY_BUDGET`.
    budget: u32,
    /// The last encode's number, never 0, which a target's cleared texels
    /// hold: each encode stamps its rays with its own.
    serial: u32,
    /// The half of each pair the frame being rendered wrote, where the
    /// stage ran in it.
    current: Option<usize>,
}

impl ScreenProbes {
    /// `lit` and `scene` are group 0's lit layout and group 1's.
    pub fn new(
        device: &wgpu::Device,
        lit: &shading::bind::LitLayout,
        scene: &wgpu::BindGroupLayout,
        size: [u32; 2],
    ) -> Self {
        let trace = [
            entry(0, uniform()),
            entry(1, float()),
            entry(2, float()),
            entry(3, written(RAYS_FORMAT)),
            entry(4, uniform()),
            entry(5, written(HALF_FORMAT)),
        ];
        Self {
            paths: TracePaths::new("screen probe rays", &TRACE, &trace, lit, scene),
            trace: HashMap::new(),
            specialisations: PipelineSpecialisations::default(),
            programs: Compiled::default(),
            params: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("screen probe parameters"),
                    size: std::mem::size_of::<Params>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            basis: crate::counters::buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("screen probe basis"),
                    contents: bytemuck::bytes_of(&Basis {
                        directions: basis::cosine_directions(),
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            ),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("screen probe irradiance"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            counts: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("screen probe counts"),
                    size: COUNTS_SIZE,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            targets: Targets::new(device, size),
            history: Kept::default(),
            budget: SCREEN_PROBE_RAY_BUDGET,
            serial: 0,
            current: None,
        }
    }

    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.paths.forget_inputs();
        if let Some(programs) = self.programs.ready_mut() {
            for pass in [
                &mut programs.place,
                &mut programs.integrate,
                &mut programs.filter,
                &mut programs.project,
                &mut programs.gather,
            ] {
                pass.groups.iter_mut().for_each(CachedGroup::forget);
            }
        }
    }

    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
        self.current = None;
    }

    /// The frame's light, where the stage ran in the frame being rendered:
    /// each lit opaque pixel's irradiance / PI over its mapped normal
    /// (rgb) and the sky's visibility there (a).
    pub fn output(&self) -> Option<ScreenProbeLight<'_>> {
        self.current.map(|half| ScreenProbeLight {
            view: &self.targets.light[half],
            half,
        })
    }

    /// What the frame kept of each pixel beside its light, where the stage
    /// ran in the frame being rendered (`screen_probe_pack_state`).
    #[cfg(feature = "diagnostics")]
    pub fn state(&self) -> Option<&wgpu::TextureView> {
        self.current.map(|half| &self.targets.state[half])
    }

    /// Asks for the trace's pipeline compiled with `lit` for the path
    /// `hardware` takes and for the other programs: the form the rays take,
    /// or none in a planning pass while either is missing.
    pub fn programs(
        &mut self,
        gpu: (&wgpu::Device, &Compiler),
        lit: LitConstants,
        hardware: Option<HardwareRays<'_>>,
    ) -> Option<Option<RayQueryForm>> {
        self.specialisations
            .retain(&mut self.trace, lit, |&(lit, _)| lit);
        // Both are asked for before a planning pass that lacks one leaves
        // the stage out.
        let form = self.paths.pipeline(
            gpu,
            hardware,
            (&mut self.trace, lit),
            "screen probe rays",
            move |creator: &Creator<'_>, shader, layout| {
                creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("screen probe rays"),
                    layout: Some(layout),
                    module: shader,
                    entry_point: Some(TRACE_ENTRY),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &lit.constants(),
                        ..Default::default()
                    },
                    cache: None,
                })
            },
        );
        let programs = self.programs.get(gpu.1, "screen probes", || Programs::new);
        programs.and(form)
    }

    /// The frame's probes and each pixel's light from them.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>) {
        self.current = None;
        let device = ctx.device;
        let lit = LitConstants::of(ctx.scene);
        let Some(form) = self.programs((device, ctx.compiler), lit, ctx.hardware_rays) else {
            return;
        };
        let size = ctx.sizes.render;
        if self.targets.size != size.map(|side| side.max(1)) {
            self.targets = Targets::new(device, size);
            self.history.forget();
            self.forget_inputs();
        }
        // History continues from the last finished frame where the stage
        // ran in it at this size (F-4); a camera cut restarts it.
        let last = self.history.last().copied();
        let continues = ctx.history.valid && last.is_some();
        let run = StageRun::after(last.as_ref().map(|state| &state.run), continues);
        let offset = lattice(run.count, self.targets.tile);
        let kept = last.filter(|_| continues);
        self.history.leave(State {
            run,
            lattice: offset,
            origin: ctx.history.origin,
        });
        self.serial = self.serial.wrapping_add(1).max(1);
        let camera = &ctx.history.camera;
        let previous = ctx.history.previous_camera.unwrap_or(*camera);
        let t = &self.targets;
        crate::counters::write_buffer(
            ctx.queue,
            &self.params,
            0,
            bytemuck::bytes_of(&Params {
                inverse_view_projection: ctx.views.reflection_camera.inverse_view_proj,
                size: t.size,
                tiles: t.tiles,
                lattice: offset,
                previous_lattice: kept.map_or(offset, |state| state.lattice),
                jitter_delta: [
                    (previous.jitter[0] - camera.jitter[0]) * 0.5,
                    (camera.jitter[1] - previous.jitter[1]) * 0.5,
                ],
                depth_unpack: [camera.projection.w_axis.z, camera.projection.z_axis.z],
                shift: kept.map_or([0.; 3], |state| {
                    (state.origin - ctx.history.origin).as_vec3().to_array()
                }),
                run: run.count,
                eye: {
                    let [x, y, z, _] = ctx.views.reflection_camera.camera_position;
                    [x, y, z]
                },
                tile: t.tile,
                serial: self.serial,
                budget: self.budget,
                fresh: 0,
                kept: 0,
            }),
        );
        let programs = self.programs.ready_mut().expect("asked for above");
        let current = run.current;
        let last = 1 - current;
        let view = wgpu::BindingResource::TextureView;
        let targets = ctx.targets;
        let timing = ctx.timing;
        let encoder = &mut *ctx.encoder;
        let dispatch = |encoder: &mut wgpu::CommandEncoder,
                        pass: &mut Pass,
                        label: &'static str,
                        entries: &[(u32, wgpu::BindingResource)],
                        groups: [u32; 2]| {
            let group = pass.groups[current].get(device, label, entries);
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: timing.and_then(|t| t.compute_pass(label)),
            });
            compute.set_pipeline(&pass.pipeline);
            compute.set_bind_group(0, group, &[]);
            compute.dispatch_workgroups(groups[0], groups[1], 1);
        };
        encoder.clear_buffer(&self.counts, 0, None);
        dispatch(
            encoder,
            &mut programs.place,
            "screen probe placement",
            &[
                (0, self.params.as_entire_binding()),
                (1, view(&targets.depth)),
                (2, view(&targets.normal)),
                (3, view(&targets.f0)),
                (4, view(&targets.motion)),
                (5, view(&t.position[last])),
                (6, view(&t.normal[last])),
                (7, view(&t.position[current])),
                (8, view(&t.normal[current])),
                (9, view(&t.source)),
                (10, self.counts.as_entire_binding()),
            ],
            t.tiles.map(|tiles| tiles.div_ceil(8)),
        );
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.params, PARAMS_COUNTS, COUNTS_SIZE);
        {
            let group = self.paths.group_at(
                device,
                ctx.hardware_rays,
                current,
                &[
                    (0, self.params.as_entire_binding()),
                    (1, view(&t.position[current])),
                    (2, view(&t.normal[current])),
                    (3, view(&t.rays)),
                    (4, self.basis.as_entire_binding()),
                    (5, view(&t.fallback)),
                ],
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("screen probe rays"),
                timestamp_writes: timing.and_then(|t| t.compute_pass("screen probe rays")),
            });
            pass.set_pipeline(
                self.trace[&(lit, form)]
                    .ready()
                    .expect("the trace's pipeline was made above"),
            );
            pass.set_bind_group(0, ctx.bindings.volume_lit(), &[]);
            pass.set_bind_group(1, &ctx.scene.scene_group, &[]);
            pass.set_bind_group(3, group, &[]);
            pass.dispatch_workgroups(t.tiles[0], t.tiles[1], 1);
        }
        dispatch(
            encoder,
            &mut programs.integrate,
            "screen probe integration",
            &[
                (0, self.params.as_entire_binding()),
                (1, view(&t.position[current])),
                (2, view(&t.normal[current])),
                (3, view(&t.source)),
                (4, view(&t.position[last])),
                (5, view(&t.normal[last])),
                (6, view(&t.radiance[last])),
                (7, view(&t.rays)),
                (8, view(&t.radiance[current])),
            ],
            t.tiles,
        );
        dispatch(
            encoder,
            &mut programs.filter,
            "screen probe filter",
            &[
                (0, self.params.as_entire_binding()),
                (1, view(&t.position[current])),
                (2, view(&t.normal[current])),
                (3, view(&t.radiance[current])),
                (4, view(&t.filtered)),
            ],
            t.tiles,
        );
        dispatch(
            encoder,
            &mut programs.project,
            "screen probe projection",
            &[
                (0, self.params.as_entire_binding()),
                (1, self.basis.as_entire_binding()),
                (2, view(&t.position[current])),
                (3, view(&t.normal[current])),
                (4, view(&t.filtered)),
                (5, view(&t.map)),
                (6, view(&t.fallback)),
            ],
            t.tiles.map(|tiles| tiles.div_ceil(8)),
        );
        dispatch(
            encoder,
            &mut programs.gather,
            "screen probe gather",
            &[
                (0, self.params.as_entire_binding()),
                (1, view(&targets.depth)),
                (2, view(&targets.normal)),
                (3, view(&targets.f0)),
                (4, view(&targets.motion)),
                (5, view(&t.position[current])),
                (6, view(&t.normal[current])),
                (7, view(&t.map)),
                (8, view(&t.light[last])),
                (9, view(&t.state[last])),
                (10, view(&t.light[current])),
                (11, view(&t.state[current])),
                (12, wgpu::BindingResource::Sampler(&self.sampler)),
            ],
            t.size.map(|side| side.div_ceil(8)),
        );
        self.current = Some(current);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl ScreenProbes {
    /// The rays a frame traces at most from here on, in place of
    /// `SCREEN_PROBE_RAY_BUDGET`.
    pub(crate) fn test_set_budget(&mut self, budget: u32) {
        self.budget = budget;
    }

    /// The lattice's size in tiles.
    pub(crate) fn test_tiles(&self) -> [u32; 2] {
        self.targets.tiles
    }

    /// A tile's side in pixels.
    pub(crate) fn test_tile(&self) -> u32 {
        self.targets.tile
    }

    /// The last encode's number, which its rays hold in their third word.
    pub(crate) fn test_serial(&self) -> u32 {
        self.serial
    }

    /// The targets the last encoded frame left, each by its name with its
    /// bytes a texel: the probes' headers, the rays (an Rgba32Uint texel
    /// for each texel of each probe, tile by tile), the probes' radiance,
    /// their light from the volume, their filtered radiance and their
    /// irradiance maps, and each pixel's light and state.
    fn test_targets(&self) -> [(&'static str, &wgpu::TextureView, u32); 9] {
        let current = self
            .history
            .left()
            .or(self.history.last())
            .map_or(0, |state| state.run.current);
        let t = &self.targets;
        [
            ("positions", &t.position[current], 16),
            ("normals", &t.normal[current], 8),
            ("rays", &t.rays, 16),
            ("radiance", &t.radiance[current], 8),
            ("volume light", &t.fallback, 8),
            ("filtered radiance", &t.filtered, 8),
            ("irradiance maps", &t.map, 8),
            ("light", &t.light[current], 8),
            ("pixel state", &t.state[current], 4),
        ]
    }

    /// What the last encoded frame left in each of its targets
    /// (`test_targets`).
    pub(crate) fn test_bytes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<(&'static str, Vec<u8>)> {
        self.test_targets()
            .map(|(name, view, bytes)| {
                (
                    name,
                    crate::test_support::read(device, queue, view.texture(), bytes),
                )
            })
            .to_vec()
    }

    /// What the last encoded frame left in its target `name`
    /// (`test_targets`).
    pub(crate) fn test_target(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        name: &str,
    ) -> Vec<u8> {
        let (_, view, bytes) = self
            .test_targets()
            .into_iter()
            .find(|(target, ..)| *target == name)
            .expect("a target of the stage");
        crate::test_support::read(device, queue, view.texture(), bytes)
    }
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 2] {
    use crate::shading::layout_tests::mirror;
    [
        mirror!(
            "screen_probes_integrate",
            "ScreenProbeParams",
            Params,
            [
                inverse_view_projection,
                size,
                tiles,
                lattice,
                previous_lattice,
                jitter_delta,
                depth_unpack,
                shift,
                run,
                eye,
                tile,
                serial,
                budget,
                fresh,
                kept,
            ]
        ),
        mirror!(
            "screen_probes_integrate",
            "ScreenProbeBasis",
            Basis,
            [directions]
        ),
    ]
}

/// The constants with WGSL twins.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 4] {
    use crate::shading::layout_tests::Constant;
    [
        Constant::new(
            "screen_probes_integrate",
            "SCREEN_PROBE_LEAST_RAYS",
            naga::Literal::U32(LEAST_RAYS),
        ),
        Constant::new(
            "screen_probes_integrate",
            "SCREEN_PROBE_SIDE",
            naga::Literal::U32(basis::SIDE as u32),
        ),
        Constant::new(
            "screen_probes_integrate",
            "SCREEN_PROBE_TEXELS",
            naga::Literal::U32(basis::TEXELS as u32),
        ),
        Constant::new(
            "screen_probes_integrate",
            "SCREEN_PROBE_MAP_SIDE",
            naga::Literal::U32(MAP_SIDE),
        ),
    ]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fill_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod filter_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod project_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod retrace_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(test)]
mod tile_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod truth_tests;
