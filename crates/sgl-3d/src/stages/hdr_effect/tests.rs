//! The HDR effect's pass on real frames: what it keeps of what a game's
//! effect returns. Its resources and compilation are tested with the
//! renderer's (`renderer::compile_tests`), and what it computes, frame by
//! frame, in the scenario suite (`tests/sgl-3d/tests/scenario_hdr_effect.rs`).
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::{Backdrop, Camera, FrameInput, Scene, ShaderSource, test_support};
use glam::{Mat4, Vec3};

// Plausible defect: an effect's negative, NaN or overflowing result
// reaching the stages after it unbounded, where bloom's downsample and
// depth of field's gather spread one such pixel over its neighbours and
// the tone map turns NaN into black or garbage. The oracle is the HDR
// effect contract: the frame keeps each channel within 0..SCENE_COLOR_MAX,
// binary16's largest finite value, and a channel that is negative or not
// finite reads 0. The NaN is made at run time from the pixel, so no
// compiler folds it.
#[test]
fn an_effects_result_is_bounded() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [32u32, 16];
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let effect = scene
        .add_hdr_effect(ShaderSource {
            wgsl: "struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let nan=bitcast<f32>(0x7fc00000u+u32(max(ctx.uv.x,0.)*0.));
 return vec3(-1.-ctx.uv.x,nan,1e30*(1.+ctx.uv.y));
}"
            .into(),
            label: "unbounded".into(),
        })
        .unwrap();
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 2., 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.5; 3]);
    input.hdr_effect = Some(scene.hdr_effect(effect, &[0; 16]).unwrap());
    let output = crate::view::targets::target(&device, "effect output", size, gbuffer::COLOR);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        &device,
        &queue,
        &mut encoder,
        &mut scene,
        &input,
        &settings,
        &output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(&mut scene);
    let bytes = test_support::read(
        &device,
        &queue,
        renderer.view.hdr_effect.output().expect("it ran").texture(),
        8,
    );
    for texel in bytes.chunks_exact(8) {
        let rgb: [f32; 3] = std::array::from_fn(|c| test_support::half(&texel[c * 2..]));
        assert_eq!(rgb, [0., 0., 65504.]);
    }
}

// Plausible defect: effect_color, the contract's bilinear read of the
// antialiased frame, filtering a texel the frame holds as +infinity (over
// binary16's range on a backend that stores overflow as infinity, where
// neither TAA nor FSR bounded it) before bounding it: the hardware filter
// gives infinity, or NaN where it weighs the texel by 0, so a read beside
// the texel reads the bound, losing its finite neighbour's share, or a
// black hole. The oracle is the contract: the frame's texels are within
// SCENE_COLOR_MAX, so effect_color is the bilinear weighting of the bounded
// texels, computed here from the weights alone. The pass runs on a frame
// made for it, which no scene this backend renders would hold.
#[test]
fn effect_color_filters_an_infinite_texel_at_its_bound() {
    use crate::view::compile::Creator;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let inf = f32::INFINITY;
    let bound = 65504_f32;
    let frame_texels = [2., inf, 4., 8.];
    let size = [frame_texels.len() as u32, 1];
    let frame = test_support::hdr_texture(
        &device,
        &queue,
        size,
        &frame_texels.map(|value| [value, value, value, 1.]),
    );
    let depth = crate::view::targets::target(&device, "effect depth", size, gbuffer::DEPTH);
    let exposure = test_support::hdr_texture(&device, &queue, [1, 1], &[[1.; 4]]);
    let mut pass = super::Pass::new(&device);
    let projection = crate::perspective(1., 2., 0.1);
    let uniform = crate::shading::hdr_effect::HdrEffectFrameUniform {
        projection: projection.to_cols_array_2d(),
        view_from_clip: projection.inverse().to_cols_array_2d(),
        world_from_view: Mat4::IDENTITY.to_cols_array_2d(),
        size: [size[0] as f32, size[1] as f32],
        ..Default::default()
    };
    queue.write_buffer(&pass.frame, 0, bytemuck::bytes_of(&uniform));
    let group = pass.group(&device, [&frame, &depth, &exposure]);
    let bounded = frame_texels.map(|value| value.min(bound));
    // Each pixel reads `offset` texels right of its centre: at the centre,
    // a weight of 0 on the next texel, and half way to it.
    for (offset, expected) in [
        (0., bounded),
        (
            0.5,
            [
                (bounded[0] + bounded[1]) / 2.,
                (bounded[1] + bounded[2]) / 2.,
                (bounded[2] + bounded[3]) / 2.,
                // The sampler clamps to the edge.
                bounded[3],
            ],
        ),
    ] {
        let source = super::program(&format!(
            "struct EffectParams {{ unused:vec4<f32>, }}
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {{
 return effect_color(ctx.uv+vec2({offset:.1}/ctx.size.x,0.));
}}"
        ));
        let pipeline = super::create_pipeline(
            &Creator::now(&device),
            &pass.pipeline_layout,
            &source,
            "effect color",
        )
        .now();
        let output = crate::view::targets::target(&device, "effect output", size, gbuffer::COLOR);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            render.set_pipeline(&pipeline);
            render.set_bind_group(0, &group, &[]);
            render.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        let bytes = test_support::read(&device, &queue, output.texture(), 8);
        for (pixel, (texel, expected)) in bytes.chunks_exact(8).zip(expected).enumerate() {
            for channel in 0..3 {
                let value = test_support::half(&texel[channel * 2..]);
                // Binary16 rounding of the output.
                assert!(
                    (value - expected).abs() <= expected * 1e-3,
                    "offset {offset}: pixel {pixel} channel {channel} reads {value}, expected {expected}"
                );
            }
        }
    }
}
