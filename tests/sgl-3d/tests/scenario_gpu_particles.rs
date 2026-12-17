//! Companion to scenario_sprites. Analytic additive radiance, ballistic
//! drift, clipping, game time and lifetime. No random distribution or
//! subjective appearance oracle. GPU counters are inspected in compile_tests.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::geometry::Pose;
use scenario::rig::{Rig, Shape, floor_gpu, gpu};
use scenario::temporal::{VIEW, px, still};
use sgl_3d::diagnostics::DiagnosticTarget::Composite;
use sgl_3d::glam::{Vec2, Vec3};
use sgl_3d::settings::Antialiasing;
use sgl_3d::{ParticleBurst, ParticlePool, SceneError, ShaderResource};

fn pool(capacity: u32) -> ParticlePool {
    ParticlePool {
        gravity: -8. * Vec3::Y,
        size: 0.32,
        soft_distance: 0.5,
        ..ParticlePool::new(capacity, [Vec3::splat(-8.), Vec3::splat(8.)])
    }
}
fn burst(x: f32, count: u32) -> ParticleBurst {
    ParticleBurst {
        count,
        position: Vec3::new(x, 0., -4.),
        velocity: Vec3::new(1., 2., 0.),
        spread: 0.,
    }
}

#[test]
fn two_cameras_share_one_ballistic_step_and_draw_different_bursts() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.add_view(VIEW, Antialiasing::Off);
    rig.look(still(0));
    rig.look_view(1, Pose::at(3. * Vec3::X));
    rig.scene.set_particle_pool(Some(pool(3))).unwrap();
    rig.scene.step_particles(0., Some(burst(0., 1))).unwrap();
    rig.render(0);
    // A submitted but unfinished frame, then a dropped encoder. Retrying
    // must not advance the first spark or accumulate the second burst twice.
    rig.scene
        .step_particles(0.25, Some(burst(5., u32::MAX)))
        .unwrap();
    rig.render_unfinished(1);
    rig.render_unsubmitted(1);
    rig.render(1);
    // x = t, y = 2t - 4t². At 4 m the half-width is 3.88 m.
    for (frame, t) in [(1, 0.25_f32), (2, 0.5), (3, 0.75), (4, 1.)] {
        if frame > 1 {
            rig.scene.step_particles(0.25, None).unwrap();
            rig.render_order(frame, &[1, 0]);
        }
        for (camera, eye) in [(0, 0.), (1, 3.)] {
            let image = rig.read_view(camera, Composite);
            let mut lit = 0;
            for y in 0..108 {
                for x in 0..192 {
                    let world = Vec2::new((x as f32 - 95.5) * px() + eye, (53.5 - y as f32) * px());
                    let mut expected = 0.;
                    for (start, n) in [(0., 1.), (5., 2.)] {
                        let d = (world - Vec2::new(start + t, 2. * t - 4. * t * t))
                            .abs()
                            .max_element();
                        if d < 0.16 && frame < 4 {
                            expected += n;
                        }
                    }
                    let value = image.value([x, y]);
                    assert_eq!(value, expected, "camera {camera}, t={t}, pixel {x},{y}");
                    lit += usize::from(value > 0.);
                }
            }
            if frame < 4 {
                assert!(lit > 0);
            }
        }
    }
}

#[test]
fn hidden_steps_pause_origin_and_reentry_preserve_motion() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.scene.set_particle_pool(Some(pool(8))).unwrap();
    rig.look(Pose::at(Vec3::X * 40.));
    rig.scene.step_particles(0.25, Some(burst(0., 1))).unwrap();
    rig.render(0);
    rig.scene.step_particles(0.25, None).unwrap();
    rig.render(1);
    rig.move_origin(Vec3::new(64., -32., 16.));
    rig.look(still(0));
    rig.views[0].input.camera_cut = true;
    rig.render(2);
    let paused = rig.read(Composite);
    assert_eq!(paused.value([108, 54]), 1.);
    rig.render(3);
    assert_eq!(paused, rig.read(Composite));
    rig.views[0].lens.size = [384, 216];
    rig.scene.step_particles(0.25, None).unwrap();
    rig.render(4);
    assert_eq!(rig.read(Composite).value([229, 145]), 1.);
    rig.scene.set_particle_pool(None).unwrap();
    rig.render(5);
    assert_eq!(rig.read(Composite).value([229, 145]), 0.);
    rig.move_origin(Vec3::new(-64., 32., -16.));
    rig.scene.set_particle_pool(Some(pool(8))).unwrap();
    rig.render(6);
    assert_eq!(rig.read(Composite).value([229, 145]), 0.);
    rig.scene.step_particles(0., Some(burst(0., 1))).unwrap();
    rig.render(7);
    assert_eq!(rig.read(Composite).value([192, 108]), 1.);
}

#[test]
fn sparks_fade_at_the_wall_and_through_absorbing_fog() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.look(still(0));
    let wall = rig.add(
        &Shape::card(Vec2::splat(4.), 0., 0.),
        Pose::at(-4.25 * Vec3::Z),
        0,
    );
    rig.scene.set_particle_pool(Some(pool(2))).unwrap();
    rig.scene.step_particles(0., Some(burst(0., 1))).unwrap();
    rig.render(0);
    assert!((rig.read(Composite).value([96, 54]) - 0.5).abs() < 0.002);
    rig.place(wall, Pose::at(-3. * Vec3::Z));
    rig.render(1);
    assert_eq!(rig.read(Composite).value([96, 54]), 0.);
    rig.remove(wall);
    let view = &mut rig.views[0];
    view.settings.atmosphere = true;
    view.input.atmosphere = true;
    view.input.fog = sgl_3d::Fog {
        density: 0.25,
        albedo: [0.; 3],
        ambient: 0.,
        length: 16.,
        ..Default::default()
    };
    rig.render(2);
    let light = rig.read(Composite).value([96, 54]);
    // Beer-Lambert at 4 m, allowing one depth slice (0.26 m).
    assert!(
        (light - (-1_f32).exp()).abs() < 0.026,
        "fogged radiance {light}"
    );
}

#[test]
fn a_registered_velocity_volume_advects_the_live_set() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.look(still(0));
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("wind"),
        size: wgpu::Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&[-4_f32, 0., 0., 0., 2., 0., 0., 0.]),
        Default::default(),
        texture.size(),
    );
    let id = rig
        .scene
        .add_shader_resource(ShaderResource::Texture3d(texture))
        .unwrap();
    rig.scene
        .set_particle_pool(Some(ParticlePool {
            velocity_field: Some(id),
            ..pool(4)
        }))
        .unwrap();
    assert!(matches!(
        rig.scene.remove_shader_resource(id),
        Err(SceneError::ShaderResourceInUse)
    ));
    rig.scene.step_particles(0.25, Some(burst(0., 1))).unwrap();
    rig.render(0);
    rig.scene.step_particles(0.25, None).unwrap();
    rig.render(1);
    // 1 m/s launch + 2 m/s right cell for half a second.
    let image = rig.read(Composite);
    assert_eq!(image.value([133, 54]), 1.);
    assert_eq!(image.value([108, 54]), 0.);
    rig.scene.set_particle_pool(None).unwrap();
    rig.scene.remove_shader_resource(id).unwrap();
}

// A race for the last slots would select different launch directions.
// Compare the saturated burst to just its prefix, then vary only the seed.
#[test]
fn overflow_keeps_the_seeded_prefix_and_drag_slows_survivors() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.look(still(0));
    let mut draw = |seed, count| {
        rig.scene
            .set_particle_pool(Some(ParticlePool {
                seed,
                gravity: Vec3::ZERO,
                ..pool(67)
            }))
            .unwrap();
        rig.scene
            .step_particles(
                0.5,
                Some(ParticleBurst {
                    spread: 1.,
                    ..burst(0., count)
                }),
            )
            .unwrap();
        rig.render(0);
        rig.read(Composite)
    };
    let prefix = draw(7, 67);
    assert_eq!(prefix, draw(7, 1024));
    assert_ne!(prefix, draw(8, 67));

    // Initial velocity 4 m/s, half-life 0.25 s. After two quarter
    // seconds, displacements of 1 and 0.5 m put the spark at x=1.5.
    rig.scene
        .set_particle_pool(Some(ParticlePool {
            gravity: Vec3::ZERO,
            drag: 4. * std::f32::consts::LN_2,
            ..pool(1)
        }))
        .unwrap();
    rig.scene
        .step_particles(
            0.25,
            Some(ParticleBurst {
                velocity: Vec3::X * 4.,
                ..burst(0., 1)
            }),
        )
        .unwrap();
    rig.render(1);
    rig.scene.step_particles(0.25, None).unwrap();
    rig.render(2);
    let light = rig.read(Composite);
    assert_eq!(light.value([133, 54]), 1.);
    assert_eq!(light.value([145, 54]), 0.);
}

#[test]
fn gpu_sparks_depart_cleanly_under_taa_and_fsr3() {
    for aa in [Antialiasing::Taa, Antialiasing::Fsr3] {
        let Some(gpu) = scenario::temporal::device(aa) else {
            continue;
        };
        let mut rig = Rig::new(&gpu, VIEW, aa, 0.);
        rig.look(still(0));
        // Settle empty background first.
        for frame in 0..4 {
            rig.render(frame);
        }
        let background = rig.read(Composite);
        rig.scene
            .set_particle_pool(Some(ParticlePool {
                lifetime: 0.4,
                gravity: Vec3::ZERO,
                ..pool(4)
            }))
            .unwrap();
        // Frame 4: spawn a spark moving along +X.
        rig.scene
            .step_particles(
                0.2,
                Some(ParticleBurst {
                    velocity: Vec3::X * 4.,
                    ..burst(-1., 1)
                }),
            )
            .unwrap();
        rig.render(4);
        let at_first = rig.read(Composite);
        let first_peak = (0..VIEW.size[1])
            .flat_map(|y| (0..VIEW.size[0]).map(move |x| [x, y]))
            .max_by(|&a, &b| at_first.value(a).total_cmp(&at_first.value(b)))
            .unwrap();
        assert!(
            at_first.value(first_peak) > 0.25,
            "{aa:?}: spark not visible on spawn frame ({})",
            at_first.value(first_peak)
        );
        // Frame 5: step past lifetime so the spark expires completely.
        rig.scene.step_particles(0.3, None).unwrap();
        rig.render(5);
        let departed = rig.read(Composite);
        assert!(
            (departed.value(first_peak) - background.value(first_peak)).abs() < 0.02,
            "{aa:?}: departed spark ghosted at {first_peak:?}: {} vs {}",
            departed.value(first_peak),
            background.value(first_peak)
        );
    }
}
