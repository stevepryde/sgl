//! The work performed by a frame with and without reflections.
use super::*;
use std::cell::RefCell;

// Defect: a frame draws passes nothing reads. Before #973 the context copied
// the previous depth buffer into a texture of its own and drew the blue
// noise every frame, which only SSR's rays read; before #1057 it drew a
// reprojected depth the resolve and SSR's temporal pass can compute where
// they read it. Oracle, from the requirement: a frame of TAA alone draws
// the resolve, and nothing else; a frame with SSR also draws the noise, once,
// before the intersection that reads it. The passes are those the effects
// ask the profiling hook to time, one call per pass drawn.
#[test]
fn a_frame_draws_only_the_passes_its_effects_read() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let depth_buffer = depth(&device, &mut encoder, 0.05);
    queue.submit([encoder.finish()]);
    let color = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[1.0, 1.0, 1.0, 1.0]),
    );
    let motion = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, 0.0, 1.0]),
    );
    let normal = texture(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba16Float,
        &half(&[0.0, 0.0, -1.0, 0.0]),
    );
    let material = texture(
        &device,
        &queue,
        wgpu::TextureFormat::R32Float,
        &0.0f32.to_le_bytes(),
    );
    let camera = camera(true, 0);
    for with_ssr in [false, true] {
        let mut context = PostFXContext::new(
            &device,
            &queue,
            post_fx_context::CreateInfo {
                transition_duration: 0.0,
            },
        );
        let mut taa = TemporalAntiAliasing::new(&device);
        let mut ssr = with_ssr.then(|| ScreenSpaceReflection::new(&device));
        let drawn = RefCell::new(Vec::new());
        // Measure the second frame, with valid history.
        for index in 0..2u32 {
            drawn.borrow_mut().clear();
            let record = |pass: &'static str| -> Option<wgpu::RenderPassTimestampWrites<'_>> {
                drawn.borrow_mut().push(pass);
                None
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            context.prepare_resources(
                &FrameDesc {
                    index,
                    width: SIZE[0],
                    height: SIZE[1],
                    output_width: SIZE[0],
                    output_height: SIZE[1],
                },
                post_fx_context::FeatureFlags::REVERSED_DEPTH,
            );
            taa.prepare_resources(&device, &context, 0);
            if let Some(ssr) = &mut ssr {
                ssr.prepare_resources(&device, &mut encoder, &mut context, FeatureFlags::NONE);
            }
            context.execute(&mut RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                prev_depth_buffer_srv: &depth_buffer,
                curr_camera: &camera,
                prev_camera: &camera,
            });
            if let Some(ssr) = &mut ssr {
                ssr.execute(&mut screen_space_reflection::RenderAttributes {
                    device: &device,
                    queue: &queue,
                    device_context: &mut encoder,
                    post_fx_context: &mut context,
                    color_buffer_srv: &color,
                    depth_buffer_srv: &depth_buffer,
                    normal_buffer_srv: &normal,
                    material_buffer_srv: &material,
                    motion_vectors_srv: &motion,
                    ssr_attribs: &ScreenSpaceReflectionAttribs::default(),
                    pass_timestamps: Some(&record),
                    reset_accumulation: index == 0,
                    frame_time: 1.0 / 60.0,
                });
            }
            taa.execute(&mut temporal_anti_aliasing::RenderAttributes {
                device: &device,
                queue: &queue,
                device_context: &mut encoder,
                post_fx_context: &context,
                color_buffer_srv: &color,
                depth_buffer_srv: &depth_buffer,
                motion_vectors_srv: &motion,
                responsive_masks: &[],
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: Some(&record),
            });
            queue.submit([encoder.finish()]);
        }
        let drawn = drawn.into_inner();
        if with_ssr {
            let position = |pass: &str| drawn.iter().position(|&drawn| drawn == pass);
            let noise = drawn
                .iter()
                .filter(|&&pass| pass == "ComputeBlueNoiseTexture")
                .count();
            assert_eq!(noise, 1, "a frame with SSR draws the noise once: {drawn:?}");
            assert!(
                position("ComputeBlueNoiseTexture") < position("ComputeIntersection"),
                "the noise is drawn before the rays that read it: {drawn:?}"
            );
            assert!(
                !drawn.contains(&"ComputePreviousDepth"),
                "the previous depth is the caller's buffer: {drawn:?}"
            );
        } else {
            assert_eq!(drawn, ["TemporalAccumulation"], "a frame of TAA alone");
        }
    }
}

// Defect: the context keeps a render-size copy of the previous depth (before
// #973, and upstream) or a reprojected depth (before #1057). Oracle: wgpu's
// own count of the device's textures (`wgpu::Instance::generate_report`)
// does not rise when the context prepares a frame's resources: the previous
// depth is the caller's buffer, and the effects reproject depth where they
// read it.
#[test]
fn the_context_holds_no_render_size_texture() {
    let instance = wgpu::Instance::default();
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error) => {
            assert!(
                !required,
                "SGL_REQUIRE_GPU is set but no adapter exists: {error}"
            );
            return;
        }
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let textures = || {
        let report = instance.generate_report().unwrap();
        report.hub_report().textures.num_allocated
    };
    let mut context = PostFXContext::new(&device, &queue, Default::default());
    let before = textures();
    context.prepare_resources(
        &FrameDesc {
            index: 0,
            width: SIZE[0],
            height: SIZE[1],
            output_width: SIZE[0],
            output_height: SIZE[1],
        },
        post_fx_context::FeatureFlags::REVERSED_DEPTH,
    );
    assert_eq!(textures(), before, "no texture of the frame's size");
}
