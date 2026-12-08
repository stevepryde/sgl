//! Deterministic SMAA 1x at SMAA 2.8's quality presets; Medium is Three.js's
//! SMAANode with SMAA 2.8's search table addressing, edge mask and two-sided
//! blending. Input is tone-mapped, display-linear colour, whose sRGB
//! encoding edges are detected on; blending writes SMAA's own target, or
//! the output where SMAA's is the frame's last pass (`Destination`). HUD
//! follows output. See README.md and the adjacent upstream licenses for
//! shader/atlas provenance.
use super::Output;
use crate::settings::SmaaQuality;
use crate::shading::gbuffer::COLOR as HDR;
use crate::view::compile::{Compiled, Compiler, Creation, Creator, SharedModule};

pub(crate) static SMAA: crate::shading::Module = crate::shading::Module {
    name: "smaa",
    source: sgl_post_fx::embed_wgsl!("smaa.wgsl"),
    deps: &[&super::tone_map::DITHER],
};
/// The entry points SMAA's pipelines are created with: each pass's
/// fragment and vertex.
pub(crate) const DETECT_ENTRY: &str = "detect";
pub(crate) const DETECT_VERTEX_ENTRY: &str = "detect_vertex";
pub(crate) const CALCULATE_ENTRY: &str = "calculate";
pub(crate) const CALCULATE_VERTEX_ENTRY: &str = "calculate_vertex";
pub(crate) const BLEND_ENTRY: &str = "blend";
pub(crate) const BLEND_DIRECT_ENTRY: &str = "blend_direct";
pub(crate) const BLEND_VERTEX_ENTRY: &str = "blend_vertex";

/// Where blending writes.
#[derive(Clone, Copy)]
pub(crate) enum Destination<'a> {
    /// A display-linear RGBA16F target a later pass presents.
    Linear(&'a wgpu::TextureView),
    /// The output, at the scene's size, with its transfer and dither.
    Output(&'a wgpu::TextureView),
}

/// The targets' formats, SMAA.hlsl's: two edge flags, four blending
/// weights, and the stencil that masks the weight pass (usage notes 1 and
/// 9), as Bevy's port holds them.
const EDGES: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;
const WEIGHTS: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MASK: wgpu::TextureFormat = wgpu::TextureFormat::Stencil8;
/// The stencil value of a pixel edge detection kept.
const MARKED: u32 = 1;

/// How a pass uses the edge mask: edge detection marks the pixels it does
/// not discard, and the weight pass runs only on those.
#[derive(Clone, Copy)]
enum Mask {
    Mark,
    Only,
}

struct Bindings {
    /// The input and whether blending writes the output, whose pipeline
    /// has its own group.
    input: wgpu::TextureView,
    direct: bool,
    groups: [wgpu::BindGroup; 3],
}
/// What SMAA holds at the scene size, only while it runs.
struct Targets {
    edges: wgpu::TextureView,
    /// `MARKED` where edge detection kept the pixel, in the frame's
    /// first two passes.
    mask: wgpu::TextureView,
    weights: wgpu::TextureView,
    inverse_size: wgpu::Buffer,
}
impl Targets {
    fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        Self {
            edges: target(device, size, EDGES, "SMAA color edges"),
            mask: target(device, size, MASK, "SMAA edge mask"),
            weights: target(device, size, WEIGHTS, "SMAA neighborhood weights"),
            inverse_size: inverse_size(device, size),
        }
    }
}
pub(crate) struct Smaa {
    size: [u32; 2],
    /// From the first frame SMAA runs at `size` until it stops or resizes.
    targets: Option<Targets>,
    bindings: Option<Bindings>,
    /// The renderer's tables, from the first frame SMAA may run.
    tables: Option<Tables>,
    linear: wgpu::Sampler,
    point: wgpu::Sampler,
    output: Output,
    shader: SharedModule,
    /// Blending, the same at every preset: into SMAA's own target, and to
    /// the output, each from the first frame that blends there.
    blend: Compiled<wgpu::RenderPipeline>,
    blend_direct: Compiled<wgpu::RenderPipeline>,
    /// The edge detection and weight pipelines of the preset last asked
    /// for, `asked`: another one replaces them, compiled or still a job.
    preset: Compiled<Preset>,
    asked: Option<SmaaQuality>,
}

/// The frame's three pipelines.
struct Pipelines<'a> {
    detect: &'a wgpu::RenderPipeline,
    calculate: &'a wgpu::RenderPipeline,
    blend: &'a wgpu::RenderPipeline,
}

struct Preset {
    detect: wgpu::RenderPipeline,
    calculate: wgpu::RenderPipeline,
}

/// SMAA.hlsl's `SMAA_PRESET_*` for `quality`, as `smaa.wgsl`'s pipeline
/// constants: the threshold and search steps, and High's and Ultra's
/// diagonal search steps and corner rounding, whose detection Low and
/// Medium disable.
fn preset(quality: SmaaQuality) -> [(&'static str, f64); 6] {
    let (threshold, steps, diagonal_and_corners) = match quality {
        SmaaQuality::Low => (0.15, 4, None),
        SmaaQuality::Medium => (0.1, 8, None),
        SmaaQuality::High => (0.1, 16, Some((8, 25))),
        SmaaQuality::Ultra => (0.05, 32, Some((16, 25))),
    };
    let detects = f64::from(u8::from(diagonal_and_corners.is_some()));
    let (diagonal_steps, rounding) = diagonal_and_corners.unwrap_or_default();
    [
        ("SMAA_THRESHOLD", threshold),
        ("SMAA_MAX_SEARCH_STEPS", f64::from(steps)),
        ("SMAA_DIAG_DETECTION", detects),
        ("SMAA_MAX_SEARCH_STEPS_DIAG", f64::from(diagonal_steps)),
        ("SMAA_CORNER_DETECTION", detects),
        ("SMAA_CORNER_ROUNDING", f64::from(rounding)),
    ]
}

fn target(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::TextureView {
    let sampled = if format == MASK {
        wgpu::TextureUsages::empty()
    } else {
        wgpu::TextureUsages::TEXTURE_BINDING
    };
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | sampled
                | if cfg!(test) {
                    wgpu::TextureUsages::COPY_SRC
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// SMAA's area and search lookup textures, which every view of a renderer
/// shares. The renderer makes them once, the first frame a view may run
/// SMAA (`renderer::frame::render`, a planning pass included), and holds
/// nothing before: decoding them takes tens of kilobytes of stack in a
/// debug build, which a stage deep in a frame cannot spare on the
/// browser's 1 MiB stack (#893).
#[derive(Clone)]
pub(crate) struct Tables {
    area: wgpu::TextureView,
    search: wgpu::TextureView,
}

impl Tables {
    /// # Panics
    ///
    /// If the embedded PNGs do not decode, which every SMAA test rules out.
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            area: lookup(
                device,
                queue,
                include_bytes!("area.png"),
                wgpu::TextureFormat::Rg8Unorm,
                "SMAA area atlas",
            ),
            search: lookup(
                device,
                queue,
                include_bytes!("search.png"),
                wgpu::TextureFormat::R8Unorm,
                "SMAA search atlas",
            ),
        }
    }
}

/// The PNG `bytes`' first channels as a texture of `format`, R8 or RG8:
/// the area atlas holds two areas and the search table one length
/// (SMAA.hlsl's AreaTex.h and SearchTex.h, RG8 and R8).
fn lookup(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::TextureView {
    let channels = format.components() as usize;
    let pixels = image::load_from_memory(bytes)
        .expect("SMAA's embedded lookup tables decode")
        .to_rgba8();
    let texels: Vec<u8> = pixels
        .as_raw()
        .chunks_exact(4)
        .flat_map(|texel| &texel[..channels])
        .copied()
        .collect();
    let size = wgpu::Extent3d {
        width: pixels.width(),
        height: pixels.height(),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    crate::counters::write_texture(
        queue,
        texture.as_image_copy(),
        &texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * channels as u32),
            rows_per_image: Some(size.height),
        },
        size,
    );
    texture.create_view(&Default::default())
}

/// A pipeline of `shader`'s `vertex_entry` and `entry` into `format`, with
/// its pipeline `constants`, using the edge mask as `mask` says.
fn pipeline(
    creator: &Creator<'_>,
    shader: &wgpu::ShaderModule,
    entry: &str,
    vertex_entry: &str,
    format: wgpu::TextureFormat,
    constants: &[(&str, f64)],
    mask: Option<Mask>,
) -> Creation<wgpu::RenderPipeline> {
    // Bevy 9d12036's SMAA stencil states (`bevy_anti_alias/src/smaa/mod.rs`):
    // the first pass replaces the stencil with the reference where a
    // fragment is not discarded, and the second passes only where it finds
    // the reference and writes nothing.
    let face = mask.map(|mask| match mask {
        Mask::Mark => wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Replace,
            depth_fail_op: wgpu::StencilOperation::Replace,
            pass_op: wgpu::StencilOperation::Replace,
        },
        Mask::Only => wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Equal,
            ..wgpu::StencilFaceState::IGNORE
        },
    });
    let options = || wgpu::PipelineCompilationOptions {
        constants,
        ..Default::default()
    };
    creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vertex_entry),
            compilation_options: options(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: options(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: face.map(|face| wgpu::DepthStencilState {
            format: MASK,
            depth_write_enabled: None,
            depth_compare: None,
            stencil: wgpu::StencilState {
                front: face,
                back: face,
                read_mask: MARKED,
                write_mask: MARKED,
            },
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn inverse_size(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Buffer {
    let values = [
        (1.0 / f64::from(size[0])) as f32,
        (1.0 / f64::from(size[1])) as f32,
    ];
    crate::counters::buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("SMAA inverse dimensions"),
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::UNIFORM,
        },
    )
}

fn texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}
fn sampler(binding: u32, sampler: &wgpu::Sampler) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    }
}

impl Smaa {
    /// SMAA, holding no program: the first frame it runs asks for them.
    /// It runs once it holds the renderer's tables (`hold_tables`).
    /// `output` is the output blending writes where SMAA's is the last
    /// pass.
    pub(crate) fn new(device: &wgpu::Device, width: u32, height: u32, output: Output) -> Self {
        let size = [width.max(1), height.max(1)];
        Self {
            size,
            targets: None,
            bindings: None,
            tables: None,
            linear: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("SMAA linear clamp"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            point: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("SMAA point clamp"),
                ..Default::default()
            }),
            output,
            shader: SharedModule::composed("SMAA 1x", &SMAA),
            blend: Compiled::default(),
            blend_direct: Compiled::default(),
            preset: Compiled::default(),
            asked: None,
        }
    }
}

impl Preset {
    /// The edge detection and weight pipelines of `quality`'s preset.
    fn new(
        creator: &Creator<'_>,
        shader: &wgpu::ShaderModule,
        quality: SmaaQuality,
    ) -> Creation<Self> {
        let constants = preset(quality);
        Creation::array(
            [
                (DETECT_ENTRY, DETECT_VERTEX_ENTRY, EDGES, Mask::Mark),
                (CALCULATE_ENTRY, CALCULATE_VERTEX_ENTRY, WEIGHTS, Mask::Only),
            ]
            .map(|(entry, vertex, format, mask)| {
                pipeline(
                    creator,
                    shader,
                    entry,
                    vertex,
                    format,
                    &constants,
                    Some(mask),
                )
            }),
        )
        .map(|[detect, calculate]| Self { detect, calculate })
    }
}

impl Smaa {
    /// Whether SMAA holds its scene-size targets.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn holds_targets(&self) -> bool {
        self.targets.is_some()
    }

    /// Holds the renderer's `tables`, before the first frame SMAA may run.
    pub(crate) fn hold_tables(&mut self, tables: &Tables) {
        self.tables.get_or_insert_with(|| tables.clone());
    }

    /// Drop groups retaining a presentation target that no longer runs.
    pub(crate) fn forget_inputs(&mut self) {
        self.bindings = None;
    }

    /// Releases the scene-size targets and the groups that hold them, while
    /// SMAA does not run; pipelines and atlases stay resident.
    pub(crate) fn release(&mut self) {
        self.bindings = None;
        self.targets = None;
    }

    /// Runs at this size from now on, releasing targets of another size;
    /// the next frame SMAA runs makes them.
    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        let size = [width.max(1), height.max(1)];
        if size != self.size {
            self.size = size;
            self.release();
        }
    }

    /// `input` antialiased into `destination`: distinct views with the
    /// current frame size. Each preset runs the same three passes with no
    /// temporal state or jitter.
    pub(crate) fn encode(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        destination: Destination<'_>,
        quality: SmaaQuality,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        // Another preset replaces the detection and weight pipelines,
        // whether the last one's were compiled or are still a job.
        if self
            .asked
            .replace(quality)
            .is_some_and(|last| last != quality)
        {
            self.preset.clear();
            self.bindings = None;
        }
        let (shader, output) = (&self.shader, self.output);
        let (direct, written) = match destination {
            Destination::Linear(view) => (false, view),
            Destination::Output(view) => (true, view),
        };
        let (blend, entry, format, encodes) = if direct {
            let encodes = f64::from(output.encodes_srgb);
            (
                &mut self.blend_direct,
                BLEND_DIRECT_ENTRY,
                output.format,
                encodes,
            )
        } else {
            (&mut self.blend, BLEND_ENTRY, HDR, 0.)
        };
        let blend = blend.get(compiler, "SMAA blend", || {
            let shader = shader.clone();
            move |creator: &Creator<'_>| {
                let [a, b, c, d, e, f] = preset(quality);
                pipeline(
                    creator,
                    shader.get(creator.device()),
                    entry,
                    BLEND_VERTEX_ENTRY,
                    format,
                    &[a, b, c, d, e, f, ("OUTPUT_ENCODES_SRGB", encodes)],
                    None,
                )
            }
        });
        let preset = self.preset.get(compiler, "SMAA", || {
            let shader = shader.clone();
            move |creator: &Creator<'_>| Preset::new(creator, shader.get(creator.device()), quality)
        });
        // Both are asked for before a planning pass that lacks one leaves
        // the passes out.
        let (Some(blend), Some(preset)) = (blend, preset) else {
            return;
        };
        let pipelines = Pipelines {
            detect: &preset.detect,
            calculate: &preset.calculate,
            blend,
        };
        let tables = self
            .tables
            .as_ref()
            .expect("the renderer readies SMAA's tables before a frame it may run in");
        let size = self.size;
        let targets = self
            .targets
            .get_or_insert_with(|| Targets::new(device, size));
        let bindings = &mut self.bindings;
        if bindings
            .as_ref()
            .is_none_or(|bindings| bindings.input != *input || bindings.direct != direct)
        {
            let detect = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SMAA detect input"),
                layout: &pipelines.detect.get_bind_group_layout(0),
                entries: &[
                    texture(0, input),
                    sampler(1, &self.linear),
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: targets.inverse_size.as_entire_binding(),
                    },
                ],
            });
            let calculate = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SMAA calculate input"),
                layout: &pipelines.calculate.get_bind_group_layout(0),
                entries: &[
                    sampler(1, &self.linear),
                    texture(2, &targets.edges),
                    texture(3, &tables.area),
                    texture(4, &tables.search),
                    sampler(5, &self.point),
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: targets.inverse_size.as_entire_binding(),
                    },
                ],
            });
            let blend = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SMAA blend input"),
                layout: &pipelines.blend.get_bind_group_layout(0),
                entries: &[
                    texture(0, input),
                    sampler(1, &self.linear),
                    texture(6, &targets.weights),
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: targets.inverse_size.as_entire_binding(),
                    },
                ],
            });
            *bindings = Some(Bindings {
                input: input.clone(),
                direct,
                groups: [detect, calculate, blend],
            });
        }
        let [detect, calculate, blend] = &bindings.as_ref().unwrap().groups;
        for (pipeline, group, view, mask) in [
            (pipelines.detect, detect, &targets.edges, Some(MARKS)),
            (
                pipelines.calculate,
                calculate,
                &targets.weights,
                Some(MASKED),
            ),
            (pipelines.blend, blend, written, None),
        ] {
            let mask = mask.map(|ops| (&targets.mask, ops));
            draw(encoder, pipeline, group, view, mask, timing);
        }
    }
}

/// Edge detection clears the mask and marks the pixels it keeps.
const MARKS: wgpu::Operations<u32> = wgpu::Operations {
    load: wgpu::LoadOp::Clear(0),
    store: wgpu::StoreOp::Store,
};
/// The weight pass reads the mask, which nothing reads after it.
const MASKED: wgpu::Operations<u32> = wgpu::Operations {
    load: wgpu::LoadOp::Load,
    store: wgpu::StoreOp::Discard,
};

/// One of SMAA's passes: `pipeline` over `group` into a cleared `view`,
/// with the edge mask and what the pass does with it, where it has one.
fn draw(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
    view: &wgpu::TextureView,
    mask: Option<(&wgpu::TextureView, wgpu::Operations<u32>)>,
    timing: Option<&crate::timing::GpuTiming>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("SMAA 1x"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: mask.map(|(view, stencil_ops)| {
            wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: None,
                stencil_ops: Some(stencil_ops),
            }
        }),
        timestamp_writes: timing.and_then(|t| t.render_pass("SMAA")),
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.set_stencil_reference(MARKED);
    pass.draw(0..3, 0..1);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) mod tests;
