//! Measured GPU radiance against independently positioned planes.
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{RenderPreset, Settings};
use crate::{Camera, FrameInput, Scene};
use glam::Mat4;
use glam::camera;
#[test]
fn soft_intersection_metric_depth_and_clear_background() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    pollster::block_on(async {
        let mut world = crate::test_support::cube();
        for vertex in &mut world.meshes[0].vertices {
            vertex.position = [vertex.position[0] * 100., vertex.position[1] * 100., -6.];
        }
        world.materials[0].unlit = true;
        world.materials[0].base = [1.; 4];
        world.materials[0].emissive = [0.; 3];
        let mut scene = Scene::new(&device, &queue);
        crate::test_support::add_static(&device, &queue, &mut scene, world);

        for size in [[25, 25], [39, 17]] {
            let color = crate::view::targets::target(
                &device,
                "soft fixture",
                size,
                crate::shading::gbuffer::COLOR,
            );
            let mut renderer = TestRenderer::for_test(
                &device,
                &queue,
                size,
                &Settings {
                    preset: RenderPreset::Low,
                    ..Settings::default()
                },
            );
            let depth = renderer.targets().depth.clone();
            for projection in [
                crate::perspective(1.2, size[0] as f32 / size[1] as f32, 0.1),
                camera::rh::proj::directx::orthographic(-50., 50., -50., 50., 100., 0.1),
            ] {
                // The frame holds glow, which its effective configuration
                // follows; each case below replaces it.
                let placeholder = [[0., 0., -1.]; 3].map(|position| crate::effects::Glow {
                    position,
                    color: [0.; 4],
                    kind: crate::effects::GlowKind::Uniform,
                    soft_distance: 0.,
                });
                scene.update_effects(&device, &queue, &placeholder).unwrap();
                let prepared = renderer.prepare_test_frame(
                    &device,
                    &queue,
                    &mut scene,
                    &FrameInput::new(Camera {
                        view: Mat4::IDENTITY,
                        projection,
                        eye: glam::Vec3::ZERO,
                    }),
                    &Settings::default(),
                );
                for plane in [3., 30.] {
                    // (distance in front of the opaque plane, fade width, independent expected fraction).
                    for (gap, width, fraction) in [
                        (-1., 2., 0.),
                        (0., 2., 0.),
                        (0.5, 2., 0.25),
                        (1., 2., 0.5),
                        (2., 2., 1.),
                        (0.5, 0., 1.),
                        (0.5, 2., 1.),
                    ] {
                        let sky = gap == 0.5 && width == 2. && fraction == 1.;
                        let z = plane - gap;
                        let vertices = [[-200., -200., -z], [600., -200., -z], [-200., 600., -z]]
                            .map(|position| crate::effects::Glow {
                                position,
                                color: [1., 2., 3., 0.4],
                                kind: crate::effects::GlowKind::Uniform,
                                soft_distance: width,
                            });
                        scene.update_effects(&device, &queue, &vertices).unwrap();
                        let mut encoder = device.create_command_encoder(&Default::default());
                        {
                            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                color_attachments: &[crate::view::targets::attachment(&color)],
                                depth_stencil_attachment: Some(
                                    wgpu::RenderPassDepthStencilAttachment {
                                        view: &depth,
                                        depth_ops: Some(wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(if sky {
                                                0.
                                            } else {
                                                projection
                                                    .project_point3(glam::Vec3::new(0., 0., -plane))
                                                    .z
                                            }),
                                            store: wgpu::StoreOp::Store,
                                        }),
                                        stencil_ops: None,
                                    },
                                ),
                                ..Default::default()
                            });
                        }
                        renderer.encode_test_transparent(
                            &device,
                            &queue,
                            &mut encoder,
                            &scene,
                            &prepared,
                            &color,
                        );
                        queue.submit([encoder.finish()]);
                        let pixels = crate::test_support::read(&device, &queue, color.texture(), 8);
                        let offset = ((size[1] / 2 * size[0] + size[0] / 2) * 8) as usize;
                        for c in 0..3 {
                            let actual = crate::test_support::half(&pixels[offset + c * 2..]);
                            let expected = 0.4 * [1., 2., 3.][c] * fraction;
                            assert!(
                                (actual - expected).abs() < 0.003,
                                "plane={plane} gap={gap} width={width} sky={sky} size={size:?} channel={c}: GPU={actual} expected={expected}"
                            );
                        }
                    }
                }
            }
        }
    });
}

// Plausible defect: the taper evaluated as WGSL's pow(1 - v, taper), which
// is undefined for 0^0 (a taper of 0 at v = 1, which `GlowProfile` allows)
// and for a negative base (v past 1, where interpolation or the game's uv
// put it), so the additive glow writes NaN or light where none belongs.
// Oracle: `GlowProfile`'s formula, (1 - v)^taper, with 0^0 = 1 and v past
// 1 counting as 1, over a smooth (unrippled) profile whose uv is the same
// at every vertex, so every fragment takes it exactly: the glow adds its
// colour times its alpha times that factor onto black.
#[test]
fn a_tapered_glow_at_and_past_its_tip_adds_finite_light() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [8, 8];
    let color = crate::view::targets::target(&device, "tip", size, crate::shading::gbuffer::COLOR);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &Settings::default());
    let depth = renderer.targets().depth.clone();
    let mut scene = Scene::new(&device, &queue);
    let glow = |v: f32, taper: f32| {
        [[-200., -200., -3.], [600., -200., -3.], [-200., 600., -3.]].map(|position| {
            crate::effects::Glow {
                position,
                color: [1., 2., 3., 0.5],
                kind: crate::effects::GlowKind::Tapered {
                    uv: [0.25, v],
                    profile: crate::effects::GlowProfile {
                        taper,
                        ripple_frequency: [0.; 2],
                        ripple_amplitude: 0.,
                    },
                },
                soft_distance: 0.,
            }
        })
    };
    scene
        .update_effects(&device, &queue, &glow(0., 1.))
        .unwrap();
    let prepared = renderer.prepare_test_frame(
        &device,
        &queue,
        &mut scene,
        &FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: crate::perspective(1.2, 1., 0.1),
            eye: glam::Vec3::ZERO,
        }),
        &Settings::default(),
    );
    // (v, taper, the factor (1 - v)^taper).
    for (v, taper, factor) in [
        (1., 0., 1.),
        (1.5, 0., 1.),
        (1., 2., 0.),
        (1.5, 1., 0.),
        (1.5, 2., 0.),
        (0.5, 2., 0.25),
        (0.5, 0., 1.),
    ] {
        scene
            .update_effects(&device, &queue, &glow(v, taper))
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[crate::view::targets::attachment(&color)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        renderer.encode_test_transparent(&device, &queue, &mut encoder, &scene, &prepared, &color);
        queue.submit([encoder.finish()]);
        let pixels = crate::test_support::read(&device, &queue, color.texture(), 8);
        for (i, texel) in pixels.chunks(8).enumerate() {
            for c in 0..3 {
                let actual = crate::test_support::half(&texel[c * 2..]);
                let expected = 0.5 * [1., 2., 3.][c] * factor;
                assert!(
                    (actual - expected).abs() < 0.003,
                    "v={v} taper={taper} texel {i} channel {c}: GPU={actual} expected={expected}"
                );
            }
        }
    }
}

// Plausible defects: the billboard's radial fade ending past the inscribed
// circle (0.52 of a side), so the quad's edges show as straight cuts where
// the circle meets them; every billboard sharing one noise pattern; and a
// billboard's pattern following the order a view draws it in (back to
// front) rather than the billboard. Oracle, from the frame's geometry: an
// orthographic view 8 by 4 m over 64 by 32 pixels, so each 4 m billboard
// covers one 32 pixel square, its uv at a pixel centre (x + 0.5) / 32; the
// mist one colour, so the frame over black is that colour times alpha.
// Every pixel whose uv lies outside the inscribed circle stays black; the
// two billboards, side by side, show different patterns; and the billboard
// listed first shows the same pattern wherever it stands and however far,
// so swapping the list swaps the patterns though the draw order stays.
#[test]
fn mist_billboards_fade_out_at_their_edges_with_their_own_noise() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [64u32, 32];
    let side = 32;
    let color = crate::view::targets::target(&device, "mist", size, crate::shading::gbuffer::COLOR);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &Settings::default());
    let depth = renderer.targets().depth.clone();
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: camera::rh::proj::directx::orthographic(-4., 4., -2., 2., 100., 0.1),
        eye: glam::Vec3::ZERO,
    });
    input.atmosphere = true;
    input.mist = crate::Mist {
        thin_color: [1000.; 3],
        dense_color: [1000.; 3],
        opacity: 1.,
        width: 4.,
        height: 4.,
        ..crate::Mist::default()
    };
    // Left nearer than right, so a view draws right then left.
    let (left, right) = ([-2., 0., -2.], [2., 0., -3.]);
    // Each billboard's square, row by row, as `color` holds it.
    let mut frame = |positions: &[[f32; 3]]| {
        let mut scene = Scene::new(&device, &queue);
        scene.update_mist(&device, positions).unwrap();
        let prepared =
            renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &Settings::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[crate::view::targets::attachment(&color)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        renderer.encode_test_transparent(&device, &queue, &mut encoder, &scene, &prepared, &color);
        queue.submit([encoder.finish()]);
        let pixels = crate::test_support::read(&device, &queue, color.texture(), 8);
        let red =
            |x: u32, y: u32| crate::test_support::half(&pixels[((y * size[0] + x) * 8) as usize..]);
        [0, side].map(|left| {
            (0..side)
                .flat_map(|y| (0..side).map(move |x| (x, y)))
                .map(|(x, y)| red(left + x, y))
                .collect::<Vec<_>>()
        })
    };
    let [first_left, first_right] = frame(&[left, right]);
    let [second_left, second_right] = frame(&[right, left]);
    for square in [&first_left, &first_right, &second_left, &second_right] {
        let (mut outside, mut shown) = (0, 0);
        for (i, &value) in square.iter().enumerate() {
            let uv = glam::Vec2::new(
                (i as u32 % side) as f32 + 0.5,
                (i as u32 / side) as f32 + 0.5,
            ) / side as f32;
            let r = (uv - 0.5).length();
            assert!(value.is_finite() && value >= 0., "pixel {i}: {value}");
            // A thousandth of a side clear of the circle, past the
            // interpolated uv's rounding.
            if r > 0.501 {
                assert_eq!(value, 0., "pixel {i} at radius {r} shows mist");
                outside += 1;
            } else if r < 0.3 && value > 0. {
                shown += 1;
            }
        }
        assert!(
            outside > 100 && shown > 50,
            "{outside} outside, {shown} shown"
        );
    }
    assert_ne!(
        first_left, first_right,
        "the two billboards share one pattern"
    );
    assert_eq!(
        first_left, second_right,
        "the first listed changed its pattern"
    );
    assert_eq!(
        first_right, second_left,
        "the second listed changed its pattern"
    );
}
