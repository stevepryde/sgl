//! Native public API coverage with the same pixel observations as WebGPU.
#![cfg(not(target_arch = "wasm32"))]

#[path = "../../../examples/sgl-velox/examples/support/checks.rs"]
mod checks;
#[path = "../../../examples/sgl-velox/examples/support/scene.rs"]
mod scene;

use checks::{Gpu, Outcome, SETTINGS, center};
use sgl_velox::{
    DEFAULT_STYLE, Emitter, Error, FrameInput, Instance, LoopError, PointLight, Renderer, Scene,
    Settings, Sun,
};

fn run(check: impl AsyncFnOnce(&Gpu) -> Outcome) {
    pollster::block_on(async {
        let instance = wgpu::Instance::default();
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
        {
            Ok(adapter) => adapter,
            Err(error) => {
                let required = cfg!(target_os = "macos")
                    || std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
                assert!(!required, "GPU required: {error}");
                eprintln!("skipping GPU test: {error}");
                return;
            }
        };
        let gpu = Gpu::new(&adapter).await.unwrap();
        let detail = gpu.checked(check(&gpu)).await.unwrap();
        println!("{detail}");
    });
}

#[test]
fn empty_scene_renders_sky_without_lights_or_timestamps() {
    run(Gpu::sky);
}
#[test]
fn foreground_moves_out_of_view() {
    run(Gpu::move_card);
}
#[test]
fn point_light_and_irradiance_independently_light_the_panel() {
    run(Gpu::lights);
}
#[test]
fn odd_resize_preserves_projection() {
    run(Gpu::resize);
}
#[test]
fn bgra_and_srgb_preserve_display_codes() {
    run(Gpu::encoding);
}
#[test]
fn removing_occluder_invalidates_cached_shadows() {
    run(Gpu::shadows);
}
#[test]
fn tour_water_reflects_selected_batches() {
    run(Gpu::reflection);
}

#[test]
fn custom_shader_helpers_must_have_bounded_work() {
    run(async |gpu| {
        let style = |helper: &str| format!("{DEFAULT_STYLE}\n{helper}");
        let make = |wgsl: &str| {
            Renderer::new(
                &gpu.device,
                SETTINGS,
                &Scene {
                    style: Some(wgsl),
                    ..Scene::default()
                },
            )
        };
        let dynamic = style("fn dynamic_count(n: u32) { for(var i=0u; i<n; i++) {} }");
        assert!(matches!(
            make(&dynamic),
            Err(Error::StyleLoop(LoopError::Unbounded { .. }))
        ));
        let nested = style(
            "
            const N=17u;
            fn inner_loop() { for(var i=0u; i<N; i++) {} }
            fn outer_loop() { for(var i=0u; i<N; i++) {inner_loop();} }
        ",
        );
        assert!(matches!(
            make(&nested),
            Err(Error::StyleLoop(LoopError::OverBudget { .. }))
        ));
        // Naga stores entry points outside the ordinary function arena.
        // A game must not sidestep callback validation by declaring one.
        let entry = style(
            "@compute @workgroup_size(1) fn extra() {
            for(var i=0u; i<u32(abs(cam.eye.w)); i++) {}
        }",
        );
        assert!(matches!(make(&entry), Err(Error::InvalidStyle(_))));
        Ok("dynamic and excessive nested work rejected".into())
    });
}

#[test]
fn vertex_displacement_can_bring_a_scaled_offscreen_panel_into_view() {
    run(async |gpu| {
        // Local displacement of -16 m becomes -128 m under the X scale.
        // Adding 16 m after scaling would still cull the panel.
        let style = DEFAULT_STYLE.replace("return v.p;", "return v.p - vec3f(16.,0.,0.);");
        let mut scene = scene::red_card(&gpu.device, &gpu.queue);
        scene.style = Some(&style);
        let batch = &mut scene.batches[0];
        batch.max_displacement = 16.;
        batch.instances[0].transform[0][0] = 8.;
        batch.instances[0].transform[3][0] = 128.;
        let mut renderer = Renderer::new(&gpu.device, SETTINGS, &scene)?;
        let image = gpu
            .capture(&mut renderer, SETTINGS, &FrameInput::default())
            .await?;
        let card = center(&image);
        assert!(
            card[0] > card[2].saturating_add(30),
            "displaced panel missing at center {card:?}"
        );
        Ok(format!("displaced panel {card:?}"))
    });
}

#[test]
fn mirrored_x_keeps_the_normal_maps_y_axis_under_a_vertical_sun() {
    run(async |gpu| {
        let mut wall = scene::panel(
            &gpu.device,
            &gpu.queue,
            [0., 0., -4.],
            [1.2, 0.9],
            false,
            [196, 196, 196, 255],
        );
        wall.cast_shadows = false;
        wall.meshes[0].textures[1] = scene::solid(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            [128, 240, 192, 255],
        );
        let scene = Scene {
            batches: vec![wall],
            sun: Sun {
                direction: [0., 1., 0.],
                intensity: 12.,
                ..Sun::default()
            },
            ..Scene::default()
        };
        let mut renderer = Renderer::new(&gpu.device, SETTINGS, &scene)?;
        let frame = FrameInput::default();
        let normal = center(&gpu.capture(&mut renderer, SETTINGS, &frame).await?);
        let mut reflected = Instance::default();
        reflected.transform[0][0] = -1.;
        renderer.set_instances(0, &[reflected])?;
        let mirror = center(&gpu.capture(&mut renderer, SETTINGS, &frame).await?);
        assert!(
            normal[1] > 140 && normal[1].abs_diff(mirror[1]) < 5,
            "mirroring X changed the upward normal response {normal:?} -> {mirror:?}"
        );
        Ok(format!("forward {normal:?}, mirror {mirror:?}"))
    });
}

#[test]
fn changing_offscreen_caster_tint_changes_light_bounced_onto_a_wall() {
    run(async |gpu| {
        let mut wall = scene::panel(
            &gpu.device,
            &gpu.queue,
            [0., 2., -4.],
            [2.4, 1.],
            false,
            [196, 196, 196, 255],
        );
        wall.cast_shadows = false;
        // The horizontal source is above the frustum. Direct sunlight is
        // perpendicular to the wall normal. Only the bounce changes hue.
        let slab = scene::panel(
            &gpu.device,
            &gpu.queue,
            [0., 5., -4.],
            [3., 0.7],
            true,
            [255; 4],
        );
        let scene = Scene {
            batches: vec![wall, slab],
            sun: Sun {
                direction: [0., 1., 0.],
                intensity: 48.,
                ..Sun::default()
            },
            ..Scene::default()
        };
        let mut renderer = Renderer::new(&gpu.device, SETTINGS, &scene)?;
        let frame = checks::above_water();
        let mut tint = Instance {
            tint: [1., 0., 0., 1.],
            ..Instance::default()
        };
        renderer.set_instances(1, &[tint])?;
        let red = center(&gpu.capture(&mut renderer, SETTINGS, &frame).await?);
        tint.tint = [0., 1., 0., 1.];
        renderer.set_instances(1, &[tint])?;
        let green = center(&gpu.capture(&mut renderer, SETTINGS, &frame).await?);
        assert!(
            red[0] > green[0] && green[1] > red[1],
            "tint did not affect bounced light {red:?} -> {green:?}"
        );
        Ok(format!("red bounce {red:?}, green bounce {green:?}"))
    });
}

fn create_overlay_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    const OVERLAY_WGSL: &str = "
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(index & 2u) * 2.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 1.0, 1.0);
}
";
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("overlay shader"),
        source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("overlay pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[test]
fn same_encoder_overlay_loads_rendered_frame() {
    run(async |gpu| {
        let Settings {
            width,
            height,
            format,
        } = SETTINGS;
        let card = scene::red_card(&gpu.device, &gpu.queue);
        let mut renderer = Renderer::new(&gpu.device, SETTINGS, &card)?;
        let view = scene::target(&gpu.device, SETTINGS);
        let pipeline = create_overlay_pipeline(&gpu.device, format);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.encode(&gpu.queue, &mut encoder, &view, &FrameInput::default())?;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..wgpu::RenderPassDescriptor::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_scissor_rect(width - 16, height - 16, 12, 12);
            pass.draw(0..3, 0..1);
        }
        let pixels = scene::read(&gpu.device, &gpu.queue, encoder, &view).await?;
        assert_eq!(
            checks::pixel(&pixels, width, width - 10, height - 10),
            [0, 255, 255, 255],
            "overlay scissor"
        );
        checks::foreground(&pixels, SETTINGS)
    });
}

#[test]
fn invalid_dimensions_and_budget_limits_return_errors() {
    run(async |gpu| {
        let new = |settings, scene: &Scene<'_>| Renderer::new(&gpu.device, settings, scene);
        let empty = Scene::default();
        let mut renderer = new(SETTINGS, &empty)?;
        for (width, height) in [(0, 64), (64, 0)] {
            assert!(
                new(
                    Settings {
                        width,
                        height,
                        ..SETTINGS
                    },
                    &empty
                )
                .is_err()
            );
            assert!(renderer.resize(width, height).is_err());
        }
        assert!(renderer.set_instances(99, &[]).is_err());
        let light = PointLight {
            position: [0., 1., -4.],
            range: 4.,
            color: [1.; 3],
            intensity: 1.,
            radius: 0.2,
            specular: 0.,
        };
        let emitter = Emitter {
            position: [0., 1., -4.],
            power: 0.1,
            color: [1.; 3],
            phase: 0.,
        };
        assert!(
            new(
                SETTINGS,
                &Scene {
                    lights: vec![light; 65],
                    ..Scene::default()
                }
            )
            .is_err()
        );
        assert!(
            new(
                SETTINGS,
                &Scene {
                    emitters: vec![emitter; 1025],
                    ..Scene::default()
                }
            )
            .is_err()
        );
        Ok("unsupported scene inputs rejected".into())
    });
}
