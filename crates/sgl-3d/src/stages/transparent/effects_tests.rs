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
                    uv: [0.; 2],
                    position,
                    color: [0.; 4],
                    kind: crate::effects::GlowKind::Uniform,
                    soft_distance: 0.,
                });
                scene
                    .update_effects(
                        &device,
                        &queue,
                        &[crate::effects::GlowBatch::new(&placeholder)],
                    )
                    .unwrap();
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
                                uv: [0.; 2],
                                position,
                                color: [1., 2., 3., 0.4],
                                kind: crate::effects::GlowKind::Uniform,
                                soft_distance: width,
                            });
                        scene
                            .update_effects(
                                &device,
                                &queue,
                                &[crate::effects::GlowBatch::new(&vertices)],
                            )
                            .unwrap();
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
                uv: [0.25, v],
                kind: crate::effects::GlowKind::Tapered {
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
        .update_effects(
            &device,
            &queue,
            &[crate::effects::GlowBatch::new(&glow(0., 1.))],
        )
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
            .update_effects(
                &device,
                &queue,
                &[crate::effects::GlowBatch::new(&glow(v, taper))],
            )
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

// Plausible defects (#1060): the mist ordered and uploaded in every frame
// though nothing it depends on changed; its order keyed on the jittered
// matrices, so antialiasing's jitter uploads it every frame all the same;
// or kept when the camera moved, the game replaced the positions, or the
// billboards changed size, so a stale order or set is drawn. Oracle: the
// library's count of the uploads this file makes
// (stages/transparent/mist.rs's call sites) in each frame of a view under
// TAA, whose jitter differs from frame to frame: some in the first, none
// in a frame where the camera, the positions (even submitted again) and
// the size are what they were, and one buffer write in each frame after
// one of them changed.
#[test]
fn still_mist_under_a_still_camera_is_ordered_and_uploaded_once() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [64u32, 32];
    let settings = Settings {
        antialiasing: crate::settings::Antialiasing::Taa,
        ..Settings::default()
    };
    let output =
        crate::view::targets::target(&device, "mist", size, crate::shading::gbuffer::COLOR);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let camera = |eye: glam::Vec3| Camera {
        view: Mat4::from_translation(-eye),
        projection: crate::perspective(1., 2., 0.1),
        eye,
    };
    let mut input = FrameInput::new(camera(glam::Vec3::ZERO));
    input.atmosphere = true;
    input.mist = crate::Mist {
        width: 4.,
        height: 4.,
        ..crate::Mist::default()
    };
    let positions = [[-2., 0., -8.], [2., 0., -12.], [0., 1., -20.]];
    scene.update_mist(&device, &positions).unwrap();
    let mut uploads = |scene: &mut Scene, input: &FrameInput| {
        let started = crate::counters::snapshot();
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        crate::counters::snapshot()
            .since(&started)
            .uploads
            .iter()
            .filter(|site| site.file.ends_with("transparent/mist.rs"))
            .map(|site| site.writes)
            .sum::<u64>()
    };
    assert!(uploads(&mut scene, &input) > 0, "the first frame");
    for frame in 0..3 {
        assert_eq!(uploads(&mut scene, &input), 0, "still frame {frame}");
    }
    scene.update_mist(&device, &positions).unwrap();
    assert_eq!(uploads(&mut scene, &input), 0, "the same positions again");
    input.camera = camera(glam::Vec3::new(0.25, 0., 0.));
    assert_eq!(uploads(&mut scene, &input), 1, "the camera moved");
    assert_eq!(uploads(&mut scene, &input), 0, "the camera still again");
    let moved = [positions[0], [2., 0., -6.], positions[2]];
    scene.update_mist(&device, &moved).unwrap();
    assert_eq!(uploads(&mut scene, &input), 1, "a position moved");
    input.mist.width = 5.;
    assert_eq!(uploads(&mut scene, &input), 1, "the billboards widened");
    assert_eq!(uploads(&mut scene, &input), 0, "nothing changed since");
}

// Plausible defects (#1060): mist culled by its positions alone, so a
// billboard whose centre stands outside the view but whose quad reaches
// into it vanishes at the frame's edge; a billboard the view cannot show
// still ordered, uploaded and drawn; and the billboards numbered after the
// cull, so one's noise pattern changes as another leaves the view. Oracle,
// from the frame's geometry: the orthographic view of the test above, 8 by
// 4 m over 64 by 32 pixels and 0.1 to 100 m deep, and 4 m billboards. One
// centred 5 m right of the axis spans 3 to 7 m, the frame's last 8 columns,
// though its centre is 1 m outside; one 20 m right, and one 50 m behind
// the eye, reach no pixel. The billboard listed second shows one pattern
// whether the first stands in the view or far outside it.
#[test]
fn mist_is_drawn_where_its_billboards_reach_the_view() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [64u32, 32];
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
    // The frame's red, row by row, and the billboards the view drew.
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
        let red: Vec<f32> = crate::test_support::read(&device, &queue, color.texture(), 8)
            .chunks(8)
            .map(crate::test_support::half)
            .collect();
        let drawn = renderer.view.transparent.mist.ready().unwrap().drawn();
        (red, drawn)
    };
    let (left, right) = ([-2., 0., -2.], [2., 0., -3.]);
    let (edge, far, behind) = ([5., 0., -2.], [20., 0., -2.], [0., 0., 50.]);
    let (shown, drawn) = frame(&[edge, far, behind]);
    assert_eq!(drawn, 1, "billboards drawn of one at the edge and two out");
    let lit = |x: usize| (0..32).any(|y| shown[y * 64 + x] > 0.);
    assert!((56..64).any(lit), "the billboard at the frame's edge shows");
    assert!(!(0..56).any(lit), "mist shows left of the billboard's quad");
    let (shown, drawn) = frame(&[far, behind]);
    assert_eq!(drawn, 0, "billboards drawn of two the view cannot show");
    assert!(shown.iter().all(|&red| red == 0.), "they show");
    let (beside, drawn_beside) = frame(&[left, right]);
    let (alone, drawn_alone) = frame(&[far, right]);
    assert_eq!([drawn_beside, drawn_alone], [2, 1], "billboards drawn");
    let right_half =
        |red: &[f32]| -> Vec<f32> { red.chunks(64).flat_map(|row| row[32..].to_vec()).collect() };
    assert!(right_half(&beside).iter().any(|&red| red > 0.));
    assert_eq!(
        right_half(&beside),
        right_half(&alone),
        "the second listed changed its pattern as the first left the view"
    );
}
