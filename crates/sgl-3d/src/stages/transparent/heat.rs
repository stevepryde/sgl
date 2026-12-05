//! Bounded camera-path heat shimmer, following Sousa, GPU Gems 2 chapter 19.
//! The caller supplies the vector field (the scene's transient heat
//! geometry); this is not physical refractive transport.
use crate::content::transient::HeatDistortion;
use crate::scene::transient::Transient;
use crate::shading::gbuffer::COLOR as HDR;
use crate::shading::vertex::{VertexLayout, vertex_layout};
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Creation, Creator};
use crate::view::targets::{attachment, hold, mask_targets, target};

pub(crate) static HEAT: crate::shading::Module = crate::shading::Module {
    name: "heat_distortion",
    source: sgl_post_fx::embed_wgsl!("heat.wgsl"),
    deps: &[],
};
/// The entry points the shimmer's pipeline is created with.
pub(crate) const VS_ENTRY: &str = "vs";
pub(crate) const FS_ENTRY: &str = "fs";
pub(crate) const FS_MASKED_ENTRY: &str = "fs_masked";
/// The heat shimmer's vertex buffer, read by `vs`.
pub(crate) const HEAT_LAYOUT: VertexLayout =
    vertex_layout!(HeatDistortion, [position, displacement, weight]);

/// `heat.wgsl`'s `View`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct View {
    camera: [[f32; 4]; 4],
    render_per_scene: [f32; 2],
    _pad: [f32; 2],
}

pub(crate) struct Heat {
    pipeline: wgpu::RenderPipeline,
    /// `pipeline` also marking the temporal transparency and composition mask
    /// (`mask_targets`).
    pipeline_masked: wgpu::RenderPipeline,
    /// The camera, the snapshot and the depth, remade when either target is.
    group: CachedGroup,
    view: wgpu::Buffer,
    source: Option<wgpu::TextureView>,
}
impl Heat {
    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("heat snapshot layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bounded heat shimmer"),
            source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&HEAT]).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // Distortion marks no reactivity, so its pass attaches that mask
        // not at all.
        let [_, composition] = mask_targets();
        let create = |masked: bool| {
            creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("bounded heat shimmer"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(VS_ENTRY),
                    compilation_options: Default::default(),
                    buffers: &[Some(HEAT_LAYOUT.buffer)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if masked { FS_MASKED_ENTRY } else { FS_ENTRY }),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: HDR,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        composition.clone(),
                    ][..if masked { 2 } else { 1 }],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = create(false);
        let pipeline_masked = create(true);
        let view = crate::counters::buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("heat stable camera"),
                contents: bytemuck::bytes_of(&View {
                    camera: glam::Mat4::IDENTITY.to_cols_array_2d(),
                    render_per_scene: [1.; 2],
                    _pad: [0.; 2],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            },
        );
        let source = None;
        pipeline
            .zip(pipeline_masked)
            .map(move |(pipeline, pipeline_masked)| Self {
                pipeline,
                pipeline_masked,
                group: CachedGroup::new(layout),
                view,
                source,
            })
    }
    /// Lets go of the snapshot and the group binding it and the depth, so
    /// that the targets a resize replaced live no longer; the next `encode`
    /// makes them again.
    pub fn release(&mut self) {
        self.source = None;
        self.group.forget();
    }
    /// Heat distortion of `color`, at the render size, in place, its
    /// displacement authored in pixels of a `scene`-sized frame. Where it
    /// covers (its weight above 0, in front of `depth`), `temporal_masks`, which
    /// the transparent draws wrote this frame, also take its weight as
    /// transparency and composition, as those draws accumulate theirs.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        transient: &Transient,
        matrix: &[[f32; 4]; 4],
        scene: [u32; 2],
        color: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        temporal_masks: Option<&[wgpu::TextureView; 2]>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        if transient.heat_count == 0 {
            return;
        }
        let size = [color.texture().width(), color.texture().height()];
        let source = hold(
            &mut self.source,
            wgpu::TextureView::texture,
            color.texture().size(),
            || target(device, "immutable heat source", size, HDR),
        );
        let view = View {
            camera: *matrix,
            render_per_scene: [0, 1].map(|axis| size[axis] as f32 / scene[axis] as f32),
            _pad: [0.; 2],
        };
        crate::counters::write_buffer(queue, &self.view, 0, bytemuck::bytes_of(&view));
        encoder.copy_texture_to_texture(
            color.texture().as_image_copy(),
            source.texture().as_image_copy(),
            color.texture().size(),
        );
        let group = self.group.get(
            device,
            "heat current source and depth",
            &[
                (0, self.view.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(source)),
                (2, wgpu::BindingResource::TextureView(depth)),
            ],
        );
        let load = |view| super::loaded(attachment(view), true);
        // The colour, then the composition mask where it marks it.
        let attachments = [
            load(color),
            temporal_masks.and_then(|[_, composition]| load(composition)),
        ];
        let count = 1 + usize::from(temporal_masks.is_some());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("camera heat before bloom and HUD"),
            color_attachments: &attachments[..count],
            timestamp_writes: timing.and_then(|t| t.render_pass("heat distortion")),
            ..Default::default()
        });
        pass.set_pipeline(if temporal_masks.is_some() {
            &self.pipeline_masked
        } else {
            &self.pipeline
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_vertex_buffer(0, transient.heat.slice(..));
        pass.draw(0..transient.heat_count, 0..1);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::content::transient::MAX_VERTICES;
    // Defects: wrong displacement scale/orientation, feedback, foreground bleed,
    // viewport clamping, stale resize resources and changes outside coverage.
    // Oracle: authored linear ramp and independently rasterized foreground stripe.
    #[test]
    fn bounded_sampling() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        pollster::block_on(async {
            let mut heat = Heat::new(&crate::view::compile::Creator::now(&device)).now();
            let mut transient = Transient::new(&device);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {let p=vec2(f32((i<<1u)&2u),f32(i&2u));return vec4(p*2.-1.,.75,1.);}".into()) });
            let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: None,
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            for size in [[32, 16], [48, 24]] {
                let color = target(&device, "ramp", size, HDR);
                let depth = target(
                    &device,
                    "foreground stripe",
                    size,
                    wgpu::TextureFormat::Depth32Float,
                );
                let pixels: Vec<u16> = (0..size[1])
                    .flat_map(|y| {
                        (0..size[0]).flat_map(move |x| {
                            [0x3c00 + x as u16 * 16, 0x3c00 + y as u16 * 16, 0, 0x3c00]
                        })
                    })
                    .collect();
                for (offset, weight, clear) in [
                    ([2.5_f32, 1.5_f32], 1., false),
                    ([-2.5, -1.5], 1., false),
                    ([0., 0.], 1., false),
                    ([2.5, 1.5], 0., false),
                    ([32., 32.], 1., false),
                    ([2.5, 1.5], 1., true),
                ] {
                    queue.write_texture(
                        color.texture().as_image_copy(),
                        bytemuck::cast_slice(&pixels),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(size[0] * 8),
                            rows_per_image: Some(size[1]),
                        },
                        color.texture().size(),
                    );
                    // Left three quarters, middle half vertically, at device depth .5.
                    let vertices = [
                        [-1., -0.5, 0.5],
                        [0.5, -0.5, 0.5],
                        [-1., 0.5, 0.5],
                        [-1., 0.5, 0.5],
                        [0.5, -0.5, 0.5],
                        [0.5, 0.5, 0.5],
                    ]
                    .map(|position| HeatDistortion {
                        position,
                        displacement: offset,
                        weight,
                    });
                    transient.update_heat(&queue, &vertices).unwrap();
                    // Failed replacement must not clear or partially overwrite a live list.
                    assert!(
                        transient
                            .update_heat(&queue, &vec![vertices[0]; MAX_VERTICES + 3])
                            .is_err()
                    );
                    if clear {
                        transient.update_heat(&queue, &[]).unwrap();
                    }
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &depth,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(0.2),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            ..Default::default()
                        });
                        pass.set_pipeline(&depth_pipeline);
                        pass.set_scissor_rect(10, 0, 1, size[1]);
                        pass.draw(0..3, 0..1);
                    }
                    heat.encode(
                        &device,
                        &queue,
                        &mut encoder,
                        &transient,
                        &glam::Mat4::IDENTITY.to_cols_array_2d(),
                        size,
                        &color,
                        &depth,
                        None,
                        None,
                    );
                    queue.submit([encoder.finish()]);
                    let actual = crate::test_support::read(&device, &queue, color.texture(), 8);
                    for y in 0..size[1] {
                        for x in 0..size[0] {
                            let i = ((y * size[0] + x) * 8) as usize;
                            let changed = weight > 0.
                                && !clear
                                && offset[0].abs() == 2.5
                                && x < size[0] * 3 / 4
                                && y >= size[1] / 4
                                && y < size[1] * 3 / 4
                                && x != 10
                                && if offset[0] > 0. {
                                    x != 7 && x != 8
                                } else {
                                    x >= 3 && x != 12 && x != 13
                                };
                            if changed {
                                let red = crate::test_support::half(&actual[i..]);
                                let green = crate::test_support::half(&actual[i + 2..]);
                                assert!(
                                    (red - (1. + (x as f32 + offset[0]) / 64.)).abs() < 0.001,
                                    "red ({x},{y}): {red}"
                                );
                                assert!(
                                    (green - (1. + (y as f32 + offset[1]) / 64.)).abs() < 0.001,
                                    "green ({x},{y}): {green}"
                                );
                            } else {
                                assert_eq!(
                                    &actual[i..i + 8],
                                    &bytemuck::cast_slice::<_, u8>(&pixels)[i..i + 8],
                                    "preserve ({x},{y}) offset {offset:?} weight {weight}"
                                );
                            }
                        }
                    }
                }
                transient.update_heat(&queue, &[]).unwrap();
            }
        });
    }

    // Defects: heat distorting anything but the complete composed frame: run
    // before a transparent draw (glow or mist would land on the composite
    // unwarped) or on another target than the composite that exposure and
    // antialiasing read (the frame would not warp); and displacing in render
    // pixels rather than the scene pixels it is authored in, which FSR's
    // render size, below the scene size, magnifies. Oracle: the same frame
    // without heat, its composite shifted by the authored two scene pixels
    // (two render pixels without FSR, one under FSR Performance's 2x)
    // wherever the heat covers it and its footprint stays on screen.
    #[test]
    fn heat_warps_the_composite_after_its_transparent_draws() {
        use crate::settings::Antialiasing;
        let Some((device, queue)) = crate::test_support::fsr_device() else {
            return;
        };
        let render = [32, 24];
        warps_by(&device, &queue, render, Antialiasing::Off, 2);
        warps_by(
            &device,
            &queue,
            render.map(|x| x * 2),
            Antialiasing::Fsr3,
            1,
        );
    }

    /// Asserts that heat of two scene pixels shifts the composite of a
    /// `size` frame under `antialiasing` by `shift` render pixels.
    fn warps_by(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: [u32; 2],
        antialiasing: crate::settings::Antialiasing,
        shift: u32,
    ) {
        use crate::effects::Glow;
        use crate::settings::{Bloom, FsrQuality, SceneResolution, Settings};
        use crate::{Camera, FrameInput, Mist, Scene, TestRenderer};
        use glam::{Mat4, Vec3};
        let mut scene = Scene::new(device, queue);
        // Glow over the whole frame, its red growing to the right.
        let glow = [
            ([-20., -20., -2.], 0.),
            ([60., -20., -2.], 4.),
            ([-20., 60., -2.], 0.),
        ]
        .map(|(position, red)| Glow {
            position,
            color: [red, 0., 0., 1.],
            ..Glow::default()
        });
        scene.update_effects(device, queue, &glow).unwrap();
        // One mist billboard across the middle of the frame.
        scene.update_mist(device, &[[0., 0., -2.]]).unwrap();
        // Heat over the whole frame, shifting it two scene pixels.
        let heat = [[-10., -10., -1.], [30., -10., -1.], [-10., 30., -1.]].map(|position| {
            HeatDistortion {
                position,
                displacement: [2., 0.],
                weight: 1.,
            }
        });
        scene.update_heat_distortion(queue, &heat).unwrap();
        let mut input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: crate::perspective(
                std::f32::consts::FRAC_PI_2,
                size[0] as f32 / size[1] as f32,
                0.1,
            ),
            eye: Vec3::ZERO,
        });
        input.camera_cut = true;
        input.atmosphere = true;
        input.mist = Mist {
            thin_color: [0., 0., 1.],
            dense_color: [0., 4., 0.],
            opacity: 1.,
            width: 3.,
            height: 3.,
            ..Mist::default()
        };
        let settings = Settings {
            scene_resolution: SceneResolution::Full,
            antialiasing,
            fsr_quality: FsrQuality::Performance,
            bloom: Bloom::Off,
            ..Settings::default()
        };
        let output = crate::view::targets::target(
            device,
            "caller output",
            size,
            crate::shading::gbuffer::COLOR,
        );
        // A fresh renderer per frame, so both frames take FSR's first jitter.
        let mut composite = |heat_distortion| {
            let settings = Settings {
                heat_distortion,
                ..settings
            };
            let mut renderer = TestRenderer::for_test(device, queue, size, &settings);
            if renderer.view.antialiasing_in_effect(&settings) != antialiasing {
                eprintln!(
                    "skipping {antialiasing:?}: it does not run here: {:?}",
                    renderer.view.fsr_error()
                );
                return None;
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                device,
                queue,
                &mut encoder,
                &mut scene,
                &input,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
            let composite = renderer.targets().composite.texture();
            Some((
                [composite.width(), composite.height()],
                crate::test_support::read(device, queue, composite, 8),
            ))
        };
        let Some((render, unwarped)) = composite(false) else {
            return;
        };
        let (_, warped) = composite(true).unwrap();
        assert_eq!(render, [32, 24], "the composite is at the render size");
        let texel = |frame: &[u8], x: u32, y: u32| {
            let i = ((y * render[0] + x) * 8) as usize;
            frame[i..i + 8].to_vec()
        };
        // A misplaced heat shows only where the frame varies across it.
        let channel = |x, channel: usize| {
            crate::test_support::half(&texel(&unwarped, x, render[1] / 2)[channel * 2..])
        };
        assert!(
            channel(4, 0) < channel(28, 0),
            "the glow must brighten to the right"
        );
        assert!(channel(16, 1) > 0., "the mist must show");
        for y in 0..render[1] {
            for x in 0..render[0] {
                let source = if x + shift < render[0] { x + shift } else { x };
                assert_eq!(
                    texel(&warped, x, y),
                    texel(&unwarped, source, y),
                    "{antialiasing:?}: ({x},{y}) is not the unwarped frame's ({source},{y})"
                );
            }
        }
    }

    // Plausible defect: a later plume's fragments that do not warp their
    // pixel (behind the opaque depth, weighing 0 or displacing nothing)
    // writing the unwarped snapshot over an earlier plume's warp, since
    // the pass does not blend. Oracle: the first plume drawn alone, which
    // shifts a linear ramp by two whole pixels (so differs from it), and
    // the same frame with each such second plume drawn after it over the
    // same pixels, texel for texel; and a second plume that does warp
    // there, which replaces the first's, as submission order says.
    #[test]
    fn a_later_plume_that_does_not_warp_keeps_an_earlier_ones_warp() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        let size = [32u32, 16];
        let pixels: Vec<u16> = (0..size[1])
            .flat_map(|y| {
                (0..size[0])
                    .flat_map(move |x| [0x3c00 + x as u16 * 16, 0x3c00 + y as u16 * 16, 0, 0x3c00])
            })
            .collect();
        let color = target(&device, "ramp", size, HDR);
        let depth = target(
            &device,
            "opaque depth",
            size,
            wgpu::TextureFormat::Depth32Float,
        );
        let mut heat = Heat::new(&crate::view::compile::Creator::now(&device)).now();
        let mut transient = Transient::new(&device);
        // Two triangles over the whole frame at device depth `z`.
        let plume = |z: f32, displacement: [f32; 2], weight: f32| {
            [
                [-1., -1.],
                [1., -1.],
                [-1., 1.],
                [-1., 1.],
                [1., -1.],
                [1., 1.],
            ]
            .map(|[x, y]| HeatDistortion {
                position: [x, y, z],
                displacement,
                weight,
            })
        };
        let mut frame = |plumes: &[HeatDistortion]| {
            queue.write_texture(
                color.texture().as_image_copy(),
                bytemuck::cast_slice(&pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size[0] * 8),
                    rows_per_image: Some(size[1]),
                },
                color.texture().size(),
            );
            transient.update_heat(&queue, plumes).unwrap();
            let mut encoder = device.create_command_encoder(&Default::default());
            // The opaque surface at device depth 0.2: heat at 0.5 lies in
            // front of it, heat at 0.1 behind.
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.2),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            heat.encode(
                &device,
                &queue,
                &mut encoder,
                &transient,
                &glam::Mat4::IDENTITY.to_cols_array_2d(),
                size,
                &color,
                &depth,
                None,
                None,
            );
            queue.submit([encoder.finish()]);
            crate::test_support::read(&device, &queue, color.texture(), 8)
        };
        let first = plume(0.5, [2., 0.], 1.);
        let alone = frame(&first);
        assert_ne!(
            alone,
            bytemuck::cast_slice::<_, u8>(&pixels),
            "the first plume warps the frame"
        );
        for (case, second) in [
            ("behind the opaque depth", plume(0.1, [-3., 1.], 1.)),
            ("weighing 0", plume(0.5, [-3., 1.], 0.)),
            ("displacing nothing", plume(0.5, [0., 0.], 1.)),
        ] {
            let both: Vec<_> = first.iter().chain(&second).copied().collect();
            assert!(
                frame(&both) == alone,
                "a second plume {case} changed the first one's warp"
            );
        }
        // A second plume that warps replaces the first's warp: one pixel
        // left instead of two, in the frame's left half where its taps stay
        // on screen.
        let both: Vec<_> = first
            .iter()
            .chain(&plume(0.5, [1., 0.], 1.))
            .copied()
            .collect();
        let replaced = frame(&both);
        for y in 0..size[1] {
            for x in 0..size[0] / 2 {
                let i = ((y * size[0] + x) * 8) as usize;
                let red = crate::test_support::half(&replaced[i..]);
                assert_eq!(red, 1. + (x + 1) as f32 / 64., "red ({x},{y})");
            }
        }
    }

    // Plausible defect: heat turning a composite texel of +infinity, which
    // RGBA16F holds where radiance passed its range on a backend that rounds
    // overflow to infinity (#464), into NaN by weighing it with a bilinear
    // weight of 0. Heat warps the composite in place, so a texel it leaves
    // or gathers may stay infinite for the readers after composition to
    // bound; NaN, which no bound removes, must not appear. Oracle: the
    // composite holds no NaN after heat displaced every pixel across
    // infinite texels, by a whole pixel across, where half its bilinear
    // taps weigh 0, and a fraction down.
    #[test]
    fn heat_over_infinite_texels_makes_no_nan() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        let size = [32u32, 24];
        let inf = f32::INFINITY;
        let infinite = [
            ([8, 8], [inf, inf, inf]),
            ([20, 10], [inf, 0.5, 0.25]),
            ([12, 16], [0.25, inf, 0.5]),
            ([25, 18], [0.5, 0.25, inf]),
        ];
        let texels: Vec<_> = (0..size[1])
            .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
            .map(|texel| {
                let [r, g, b] = infinite
                    .iter()
                    .find(|(at, _)| *at == texel)
                    .map_or([0.2, 0.1, 0.05], |(_, color)| *color);
                [r, g, b, 1.]
            })
            .collect();
        let halves: Vec<u16> = texels
            .iter()
            .flatten()
            .map(|&value| crate::test_support::to_half(value))
            .collect();
        let color = target(&device, "infinite composite", size, HDR);
        queue.write_texture(
            color.texture().as_image_copy(),
            bytemuck::cast_slice(&halves),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * 8),
                rows_per_image: Some(size[1]),
            },
            color.texture().size(),
        );
        let depth = target(
            &device,
            "far depth",
            size,
            wgpu::TextureFormat::Depth32Float,
        );
        let mut heat = Heat::new(&crate::view::compile::Creator::now(&device)).now();
        let mut transient = Transient::new(&device);
        // The whole frame, in front of the cleared depth.
        let vertices = [
            [-1., -1., 0.5],
            [1., -1., 0.5],
            [-1., 1., 0.5],
            [-1., 1., 0.5],
            [1., -1., 0.5],
            [1., 1., 0.5],
        ]
        .map(|position| HeatDistortion {
            position,
            // Whole across, so each pixel's right-hand taps weigh 0.
            displacement: [2., -0.75],
            weight: 1.,
        });
        transient.update_heat(&queue, &vertices).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.2),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        heat.encode(
            &device,
            &queue,
            &mut encoder,
            &transient,
            &glam::Mat4::IDENTITY.to_cols_array_2d(),
            size,
            &color,
            &depth,
            None,
            None,
        );
        queue.submit([encoder.finish()]);
        let actual = crate::test_support::read(&device, &queue, color.texture(), 8);
        let nan = actual
            .chunks_exact(2)
            .filter(|value| {
                let bits = u16::from_le_bytes([value[0], value[1]]);
                bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0
            })
            .count();
        assert_eq!(nan, 0, "NaN channels in the warped composite");
        // Heat moved the infinite texels, so it ran over them.
        assert_ne!(actual, bytemuck::cast_slice::<_, u8>(&halves));
    }
}
