//! Companion to scenario_sprites. Analytic additive radiance, ballistic
//! drift, clipping, game time and lifetime. No random distribution or
//! subjective appearance oracle. GPU counters are inspected in compile_tests.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::geometry::Pose;
use scenario::rig::{Rig, Shape, floor_gpu, gpu};
use scenario::temporal::{VIEW, px, still};
use sgl_3d::diagnostics::DiagnosticTarget::{Antialiased, Composite};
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
// A flat white image isolates the analytic square footprint, so every
// covered pixel measures the ballistic/medium contribution directly.
fn square(rig: &mut Rig, mut pool: ParticlePool) -> sgl_3d::ParticlePoolId {
    let image =
        sgl_3d::asset::Image::Rgba8(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
    pool.image = Some(
        rig.scene
            .add_sprite_image(&rig.gpu.device, &rig.gpu.queue, &image)
            .unwrap(),
    );
    pool.fade_in = 0.;
    rig.scene.add_particle_pool(pool).unwrap()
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
    let particles = square(&mut rig, pool(3));
    rig.scene
        .step_particle_pool(particles, 0., &[burst(0., 1)])
        .unwrap();
    rig.render(0);
    // A submitted but unfinished frame, then a dropped encoder. Retrying
    // must not advance the first spark or accumulate the second burst twice.
    rig.scene
        .step_particle_pool(particles, 0.25, &[burst(5., u32::MAX)])
        .unwrap();
    rig.render_unfinished(1);
    rig.render_unsubmitted(1);
    rig.render(1);
    // x = t, y = 2t - 4t². At 4 m the half-width is 3.88 m.
    for (frame, t) in [(1, 0.25_f32), (2, 0.5), (3, 0.75), (4, 1.)] {
        if frame > 1 {
            rig.scene.step_particle_pool(particles, 0.25, &[]).unwrap();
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
    let particles = square(&mut rig, pool(8));
    rig.look(Pose::at(Vec3::X * 40.));
    rig.scene
        .step_particle_pool(particles, 0.25, &[burst(0., 1)])
        .unwrap();
    rig.render(0);
    rig.scene.step_particle_pool(particles, 0.25, &[]).unwrap();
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
    rig.scene.step_particle_pool(particles, 0.25, &[]).unwrap();
    rig.render(4);
    assert_eq!(rig.read(Composite).value([229, 145]), 1.);
    rig.scene.remove_particle_pool(particles).unwrap();
    rig.render(5);
    assert_eq!(rig.read(Composite).value([229, 145]), 0.);
    rig.move_origin(Vec3::new(-64., 32., -16.));
    let particles = square(&mut rig, pool(8));
    rig.render(6);
    assert_eq!(rig.read(Composite).value([229, 145]), 0.);
    rig.scene
        .step_particle_pool(particles, 0., &[burst(0., 1)])
        .unwrap();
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
    let particles = square(&mut rig, pool(2));
    rig.scene
        .step_particle_pool(particles, 0., &[burst(0., 1)])
        .unwrap();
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
    let particles = square(
        &mut rig,
        ParticlePool {
            velocity_field: Some(id),
            ..pool(4)
        },
    );
    assert!(matches!(
        rig.scene.remove_shader_resource(id),
        Err(SceneError::ShaderResourceInUse)
    ));
    rig.scene
        .step_particle_pool(particles, 0.25, &[burst(0., 1)])
        .unwrap();
    rig.render(0);
    rig.scene.step_particle_pool(particles, 0.25, &[]).unwrap();
    rig.render(1);
    // 1 m/s launch + 2 m/s right cell for half a second.
    let image = rig.read(Composite);
    assert_eq!(image.value([133, 54]), 1.);
    assert_eq!(image.value([108, 54]), 0.);
    rig.scene.remove_particle_pool(particles).unwrap();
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
        let particles = square(
            &mut rig,
            ParticlePool {
                seed,
                gravity: Vec3::ZERO,
                ..pool(67)
            },
        );
        rig.scene
            .step_particle_pool(
                particles,
                0.5,
                &[ParticleBurst {
                    spread: 1.,
                    ..burst(0., count)
                }],
            )
            .unwrap();
        rig.render(0);
        rig.scene.remove_particle_pool(particles).unwrap();
        rig.read(Composite)
    };
    let prefix = draw(7, 67);
    assert_eq!(prefix, draw(7, 1024));
    assert_ne!(prefix, draw(8, 67));

    // Initial velocity 4 m/s, half-life 0.25 s. After two quarter
    // seconds, displacements of 1 and 0.5 m put the spark at x=1.5.
    let particles = square(
        &mut rig,
        ParticlePool {
            gravity: Vec3::ZERO,
            drag: 4. * std::f32::consts::LN_2,
            ..pool(1)
        },
    );
    rig.scene
        .step_particle_pool(
            particles,
            0.25,
            &[ParticleBurst {
                velocity: Vec3::X * 4.,
                ..burst(0., 1)
            }],
        )
        .unwrap();
    rig.render(1);
    rig.scene.step_particle_pool(particles, 0.25, &[]).unwrap();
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
        let background = rig.read(Antialiased);
        let particles = square(
            &mut rig,
            ParticlePool {
                lifetime: 0.4,
                gravity: Vec3::ZERO,
                ..pool(4)
            },
        );
        // Frame 4: spawn a spark moving along +X.
        rig.scene
            .step_particle_pool(
                particles,
                0.2,
                &[ParticleBurst {
                    velocity: Vec3::X * 4.,
                    ..burst(-1., 1)
                }],
            )
            .unwrap();
        rig.render(4);
        let at_first = rig.read(Antialiased);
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
        rig.scene.step_particle_pool(particles, 0.3, &[]).unwrap();
        rig.render(5);
        let departed = rig.read(Antialiased);
        assert!(
            (departed.value(first_peak) - background.value(first_peak)).abs() < 0.02,
            "{aa:?}: departed spark ghosted at {first_peak:?}: {} vs {}",
            departed.value(first_peak),
            background.value(first_peak)
        );
    }
}

fn stationary(x: f32, count: u32) -> ParticleBurst {
    ParticleBurst {
        velocity: Vec3::ZERO,
        ..burst(x, count)
    }
}

#[test]
fn radial_coverage_fades_smoothly_and_grows_over_life() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let id = rig
        .scene
        .add_particle_pool(ParticlePool {
            size: px() * 40.,
            size_scale: [0.5, 1.5],
            gravity: Vec3::ZERO,
            fade_in: 0.25,
            fade_out: 0.25,
            ..pool(1)
        })
        .unwrap();
    // Align the centre with a pixel so that size cannot change its intensity.
    let spark = ParticleBurst {
        position: Vec3::new(px() / 2., -px() / 2., -4.),
        ..stationary(0., 1)
    };
    rig.scene.step_particle_pool(id, 0., &[spark]).unwrap();
    rig.render(0);
    assert_eq!(rig.read(Composite).value([96, 54]), 0.);
    for (frame, dt, alpha) in [
        (1, 0.0625, 0.15625),
        (2, 0.0625, 0.5),
        (3, 0.375, 1.),
        (4, 0.375, 0.5),
        (5, 0.125, 0.),
    ] {
        rig.scene.step_particle_pool(id, dt, &[]).unwrap();
        rig.render(frame);
        let image = rig.read(Composite);
        let center = image.value([96, 54]);
        assert!((center - alpha).abs() < 0.002, "{frame}: {center}");
        if frame == 3 {
            let mid = image.value([106, 54]);
            assert!(center > mid && mid > 0.);
            for x in [78, 114] {
                for y in [36, 72] {
                    assert_eq!(image.value([x, y]), 0.);
                }
            }
        }
        // The radius at ages 1/8, 1/2, 7/8 is 12.5, 20, 27.5 pixels.
        if (2..=4).contains(&frame) {
            assert_eq!(image.value([111, 54]) > 0., frame >= 3);
            assert_eq!(image.value([119, 54]) > 0., frame == 4);
        }
    }
}

#[test]
fn burst_prefix_shares_capacity_with_survivors_and_an_independent_image_pool() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let sparks = rig
        .scene
        .add_particle_pool(ParticlePool {
            gravity: Vec3::ZERO,
            ..pool(4)
        })
        .unwrap();
    // Put the orb centres on the sampled pixels to count admitted births.
    let orb = |x: f32, count| ParticleBurst {
        position: Vec3::new((x - 95.5) * px(), -0.5 * px(), -4.),
        ..stationary(0., count)
    };
    let image = sgl_3d::asset::Image::Rgba8(image::RgbaImage::from_fn(2, 2, |x, y| match (x, y) {
        (0, 0) => image::Rgba([255, 0, 0, 128]),
        (1, 1) => image::Rgba([0, 255, 0, 255]),
        _ => image::Rgba([0; 4]),
    }));
    let sheet = rig
        .scene
        .add_sprite_image(&gpu.device, &gpu.queue, &image)
        .unwrap();
    let mist = ParticlePool {
        blend: sgl_3d::ParticleBlend::Blended,
        image: Some(sheet),
        size: 1.,
        gravity: Vec3::ZERO,
        ..pool(1)
    };
    let mist_id = rig.scene.add_particle_pool(mist).unwrap();
    assert!(matches!(
        rig.scene.remove_sprite_image(sheet),
        Err(SceneError::SpriteImageInUse)
    ));
    rig.scene
        .step_particle_pool(sparks, 0., &[orb(46., 1)])
        .unwrap();
    rig.render(0);
    rig.scene
        .step_particle_pool(
            sparks,
            0.25,
            &[orb(71., 1), orb(96., u32::MAX), orb(120., 1)],
        )
        .unwrap();
    rig.scene
        .step_particle_pool(mist_id, 0.25, &[stationary(2., 1)])
        .unwrap();
    assert!(matches!(
        rig.scene.step_particle_pool(mist_id, 0.1, &[]),
        Err(SceneError::ParticleStepPending)
    ));
    rig.render_unfinished(1);
    rig.render(1);
    let frame = rig.read(Composite);
    for (x, n) in [(46, 1.), (71, 1.), (96, 2.), (120, 0.)] {
        assert!((frame.value([x, 54]) - n).abs() < 0.002, "{x}");
    }
    assert!((frame.at([137, 46])[0] - 128. / 255.).abs() < 0.002);
    assert_eq!(frame.value([153, 46]), 0.);
    assert_eq!(frame.at([153, 62])[1], 1.);
    rig.scene.remove_particle_pool(mist_id).unwrap();
    rig.scene.remove_sprite_image(sheet).unwrap();
    assert!(matches!(
        rig.scene.add_particle_pool(mist),
        Err(SceneError::UnknownSpriteImage)
    ));
    assert!(matches!(
        rig.scene.step_particle_pool(mist_id, 0.1, &[]),
        Err(SceneError::MissingParticlePool)
    ));
    rig.render(2);
    assert!((rig.read(Composite).value([96, 54]) - 2.).abs() < 0.002);
}

#[test]
fn both_blends_use_coverage_and_only_alpha_over_adds_in_scattering() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.5);
    for (blend, x) in [
        (sgl_3d::ParticleBlend::Additive, -0.5),
        (sgl_3d::ParticleBlend::Blended, 0.5),
    ] {
        let id = square(
            &mut rig,
            ParticlePool {
                blend,
                gravity: Vec3::ZERO,
                color: [1., 0., 0., 0.5],
                ..pool(1)
            },
        );
        rig.scene
            .step_particle_pool(id, 0., &[stationary(x, 1)])
            .unwrap();
    }
    rig.render(0);
    let clear = rig.read(Composite);
    assert_eq!(&clear.at([83, 54])[..3], &[1., 0.5, 0.5]);
    assert_eq!(&clear.at([108, 54])[..3], &[0.75, 0.25, 0.25]);
    let view = &mut rig.views[0];
    view.settings.atmosphere = true;
    view.input.atmosphere = true;
    view.input.hemisphere_light.sky_color = [1.; 3];
    view.input.hemisphere_light.ground_color = [1.; 3];
    view.input.hemisphere_light.intensity = std::f32::consts::PI;
    view.input.fog = sgl_3d::Fog {
        density: 0.25,
        albedo: [1.; 3],
        ambient: 1.,
        length: 16.,
        ..Default::default()
    };
    rig.render(1);
    let fog = rig.read(Composite);
    let background = fog.at([95, 54])[1];
    let add = fog.at([83, 54]);
    let over = fog.at([108, 54]);
    // In achromatic fog only the red excess carries transmitted light.
    for color in [add, over] {
        assert!(
            (color[0] - color[1] - 0.5 * (-1_f32).exp()).abs() < 0.02,
            "{color:?}"
        );
    }
    assert!(
        (add[1] - background).abs() < 0.01,
        "{add:?} vs {background}"
    );
    assert!(over[1] > 0.5 * background + 0.1, "{over:?} vs {background}");
}

#[test]
fn birth_jitter_is_stable_and_repeats_after_a_submitted_retry() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let mut run = |seed, retry, atlas| {
        let id = square(
            &mut rig,
            ParticlePool {
                atlas,
                size_jitter: 0.5,
                brightness_jitter: 0.5,
                seed,
                size: 1.,
                gravity: Vec3::ZERO,
                ..pool(2)
            },
        );
        rig.scene
            .step_particle_pool(id, 0.25, &[stationary(-1., 1), stationary(1., 1)])
            .unwrap();
        if retry {
            rig.render_unfinished(0);
        }
        rig.render(0);
        let frame = rig.read(Composite);
        rig.scene.step_particle_pool(id, 0.25, &[]).unwrap();
        rig.render(1);
        assert_eq!(frame, rig.read(Composite));
        // Expire both births, then compare the next seed to a fresh pool
        // starting two words later. A retry must not consume them twice.
        rig.scene.step_particle_pool(id, 0.5, &[]).unwrap();
        rig.render(2);
        rig.scene
            .step_particle_pool(id, 0.25, &[stationary(-1., 1)])
            .unwrap();
        rig.render(3);
        let next = rig.read(Composite).value([71, 54]);
        rig.scene.remove_particle_pool(id).unwrap();
        let width = (0..96).filter(|&x| frame.value([x, 54]) > 0.).count();
        let brightness = frame.value([71, 54]);
        assert!((12..=38).contains(&width) && (0.5..=1.5).contains(&brightness));
        assert_ne!(brightness, frame.value([120, 54]));
        (width, brightness, frame.value([120, 54]), next)
    };
    let first = run(7, true, None);
    // A one-cell random atlas exercises the immutable word without changing
    // the white square. Size and brightness must match the ordinary path.
    assert_eq!(
        first,
        run(
            7,
            true,
            Some(sgl_3d::ParticleAtlas {
                columns: 1,
                rows: 1,
                mode: sgl_3d::ParticleAtlasMode::RandomCell
            })
        )
    );
    assert_eq!(first, run(7, false, None));
    let other = run(8, false, None);
    assert_eq!(first.2, other.1);
    assert_eq!(first.3, run(9, false, None).1);
    assert_ne!(first.0, other.0);
    assert_ne!(first.1, other.1);
}

#[test]
fn enlarged_particles_reach_the_view_from_an_offscreen_box() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let id = square(
        &mut rig,
        ParticlePool {
            bounds: [Vec3::new(4.3, -0.1, -4.01), Vec3::new(4.5, 0.1, -3.99)],
            gravity: Vec3::ZERO,
            size: 0.1,
            size_scale: [1., 24.],
            ..pool(1)
        },
    );
    rig.scene
        .step_particle_pool(id, 0.75, &[stationary(4.4, 1)])
        .unwrap();
    rig.render(0);
    assert_eq!(rig.read(Composite).value([191, 54]), 1.);
}

#[test]
fn shutter_samples_share_a_single_multi_burst_step() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let id = square(
        &mut rig,
        ParticlePool {
            gravity: Vec3::ZERO,
            size: 0.5,
            ..pool(2)
        },
    );
    let view = &rig.views[0];
    let mut session = sgl_3d::CaptureSession::new(
        &gpu.device,
        &gpu.queue,
        rig.scene,
        wgpu::TextureFormat::Rgba8Unorm,
        VIEW.size,
        &view.settings,
    )
    .unwrap();
    let mut request = sgl_3d::CaptureRequest::still(0, 0., 4.try_into().unwrap());
    request.shutter = Some(std::time::Duration::from_millis(16));
    for frame in 0..2 {
        request.frame = frame;
        let output = pollster::block_on(session.capture(
            request,
            &view.output.0,
            None,
            |scene, sample| {
                if sample.is_first() {
                    let bursts = [-1., 1.].map(|x| ParticleBurst {
                        velocity: Vec3::X * 2.,
                        ..stationary(x, 1)
                    });
                    scene.step_particle_pool(id, 0.25, if frame == 0 { &bursts } else { &[] })?;
                }
                Ok::<_, SceneError>(view.input)
            },
        ))
        .unwrap()
        .read_hdr()
        .unwrap();
        // A half metre per frame, irrespective of the four submitted samples.
        for x in if frame == 0 { [83, 133] } else { [96, 145] } {
            assert_eq!(output.rgb[54 * 192 + x], [1.; 3]);
        }
    }
}

#[test]
fn fractional_steps_expire_on_the_same_frame_as_gpu_f32_age() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let id = square(
        &mut rig,
        ParticlePool {
            lifetime: 1.0,
            gravity: Vec3::ZERO,
            size: 1.0,
            fade_in: 0.,
            fade_out: 0.,
            ..pool(2)
        },
    );
    let dt = 1.0_f32 / 60.0;
    // Step 1 spawns and advances by dt; steps 2..=60 accumulate 60 * (1/60) in f32
    // (~0.999999702 < 1.0), so the particle must still be live on frame 59 and expire on 60.
    rig.scene
        .step_particle_pool(id, dt, &[stationary(0., 1)])
        .unwrap();
    rig.render(0);
    for frame in 1..60 {
        rig.scene.step_particle_pool(id, dt, &[]).unwrap();
        rig.render(frame);
    }
    assert!(
        rig.read(Composite).value([96, 54]) > 0.5,
        "CPU prematurely expired particle while GPU f32 age was still < lifetime"
    );
    rig.scene.step_particle_pool(id, dt, &[]).unwrap();
    rig.render(60);
    assert_eq!(
        rig.read(Composite).value([96, 54]),
        0.,
        "particle should expire on step 61 when f32 age >= lifetime"
    );
}

const QUADRANTS: [[f32; 3]; 4] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1.; 3]];

fn sheet_pool(rig: &mut Rig, side: u32) -> ParticlePool {
    let image = sgl_3d::asset::Image::Rgba8(image::RgbaImage::from_fn(side, side, |x, y| {
        let [r, g, b] =
            QUADRANTS[(x * 2 / side + y * 2 / side * 2) as usize].map(|v| (255. * v) as u8);
        image::Rgba([r, g, b, 255])
    }));
    ParticlePool {
        image: Some(
            rig.scene
                .add_sprite_image(&rig.gpu.device, &rig.gpu.queue, &image)
                .unwrap(),
        ),
        gravity: Vec3::ZERO,
        size: 1.6,
        fade_in: 0.,
        fade_out: 0.,
        ..pool(8)
    }
}

#[test]
fn image_quadrants_turn_about_the_centre_in_both_directions() {
    use std::f32::consts::{FRAC_PI_2, TAU};
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let p = sheet_pool(&mut rig, 16);
    let mut ids = Vec::new();
    for (x, spin) in [(-1., TAU), (1., -TAU)] {
        let id = rig
            .scene
            .add_particle_pool(ParticlePool {
                rotation: FRAC_PI_2,
                angular_velocity: spin,
                ..p
            })
            .unwrap();
        rig.scene
            .step_particle_pool(id, 0., &[stationary(x, 1)])
            .unwrap();
        ids.push(id);
    }
    // A positive quarter turn puts green at top left. Another brings
    // white there, while a reverse turn restores red.
    for (frame, expected) in [[1, 1], [3, 0]].into_iter().enumerate() {
        if frame > 0 {
            for &id in &ids {
                rig.scene.step_particle_pool(id, 0.25, &[]).unwrap();
            }
        }
        rig.render(frame as u32);
        let image = rig.read(Composite);
        for (x, index) in [61, 111].into_iter().zip(expected) {
            assert_eq!(image.at([x, 44])[..3], QUADRANTS[index]);
        }
    }
}

#[test]
fn seeded_angles_repeat_and_spin_jitter_only_acts_after_birth() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let p = sheet_pool(&mut rig, 16);
    let mut run = |rotation_jitter, angular_velocity_jitter, seed| {
        let id = rig
            .scene
            .add_particle_pool(ParticlePool {
                rotation_jitter,
                angular_velocity_jitter,
                seed,
                ..p
            })
            .unwrap();
        rig.scene
            .step_particle_pool(id, 0., &[stationary(0., 1)])
            .unwrap();
        rig.render(0);
        let birth = rig.read(Composite);
        rig.scene.step_particle_pool(id, 0.5, &[]).unwrap();
        rig.render(1);
        rig.scene.remove_particle_pool(id).unwrap();
        (birth, rig.read(Composite))
    };
    let still = run(0., 0., 7);
    let turned = run(2., 0., 7);
    assert!(turned.0 != still.0 && turned.0 == turned.1);
    assert!(turned == run(2., 0., 7) && turned != run(2., 0., 8));
    let spinning = run(0., 4., 7);
    assert!(spinning.0 == still.0 && spinning.1 != still.1 && spinning.1 != turned.1);
}

#[test]
fn appearance_jitter_is_independent_of_the_next_births_velocity() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let p = ParticlePool {
        seed: 1561,
        ..sheet_pool(&mut rig, 16)
    };
    // PCG RXS-M-XS reference outputs for the next birth's velocity
    // (inputs 7810..7812) are 58319163, 738648191, 654565620. All turn
    // clockwise as signed noise, and select cells 3, 3, 0 modulo four.
    // A quadrant probe above and slightly left of the first centre sees
    // green only for a positive turn. Its independent cell is blue.
    for (pool, expected) in [
        (
            ParticlePool {
                rotation_jitter: std::f32::consts::FRAC_PI_2,
                ..p
            },
            QUADRANTS[1],
        ),
        (
            ParticlePool {
                angular_velocity_jitter: std::f32::consts::PI,
                ..p
            },
            QUADRANTS[1],
        ),
        (
            ParticlePool {
                atlas: Some(sgl_3d::ParticleAtlas {
                    columns: 2,
                    rows: 2,
                    mode: sgl_3d::ParticleAtlasMode::RandomCell,
                }),
                ..p
            },
            QUADRANTS[2],
        ),
    ] {
        let id = rig.scene.add_particle_pool(pool).unwrap();
        let next = ParticleBurst {
            spread: 2.,
            ..stationary(2., 1)
        };
        rig.scene
            .step_particle_pool(id, 0.5, &[stationary(-1.5, 1), next])
            .unwrap();
        rig.render(0);
        let image = rig.read(Composite);
        assert_eq!(image.at([55, 43])[..3], expected);
        // The adjacent burst drifts to (1.027, -0.656, -4.695).
        // Its projected centre is the midpoint of the rotated square.
        let mut min = Vec2::INFINITY;
        let mut max = Vec2::NEG_INFINITY;
        for y in 0..108 {
            for x in 90..192 {
                if image.value([x, y]) > 0. {
                    let xy = Vec2::new(x as f32, y as f32);
                    min = min.min(xy);
                    max = max.max(xy);
                }
            }
        }
        let centre = (min + max) * 0.5;
        assert!(centre.distance(Vec2::new(117.1, 67.3)) < 1., "{centre}");
        rig.scene.remove_particle_pool(id).unwrap();
    }
}

#[test]
fn lifetime_hdr_colour_and_opacity_are_independent() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let id = square(
        &mut rig,
        ParticlePool {
            gravity: Vec3::ZERO,
            color: [4., 0., 2., 0.5],
            color_end: Some([0., 8., 2.]),
            fade_out: 0.5,
            ..pool(1)
        },
    );
    rig.scene
        .step_particle_pool(id, 0., &[stationary(0., 1)])
        .unwrap();
    // Half opacity until midlife, then a further half at 3/4 life.
    for (frame, rgb) in [[2., 0., 1.], [1.5, 1., 1.], [1., 2., 1.], [0.25, 1.5, 0.5]]
        .into_iter()
        .enumerate()
    {
        if frame > 0 {
            rig.scene.step_particle_pool(id, 0.25, &[]).unwrap();
        }
        rig.render(frame as u32);
        assert_eq!(rig.read(Composite).at([96, 54])[..3], rgb);
    }
}

#[test]
fn one_texel_flipbook_cells_do_not_bleed_or_wrap() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let p = sheet_pool(&mut rig, 2);
    let id = rig
        .scene
        .add_particle_pool(ParticlePool {
            atlas: Some(sgl_3d::ParticleAtlas {
                columns: 2,
                rows: 2,
                mode: sgl_3d::ParticleAtlasMode::Flipbook,
            }),
            ..p
        })
        .unwrap();
    rig.scene
        .step_particle_pool(id, 0., &[stationary(0., 1)])
        .unwrap();
    for (frame, index) in [0, 1, 2, 3, 3].into_iter().enumerate() {
        if frame > 0 {
            rig.scene
                .step_particle_pool(id, if frame == 4 { 0.249 } else { 0.25 }, &[])
                .unwrap();
        }
        rig.render(frame as u32);
        let image = rig.read(Composite);
        for point in [[78, 36], [96, 54], [113, 71]] {
            assert_eq!(image.at(point)[..3], QUADRANTS[index]);
        }
    }
}

// The first boundary of cell 4095 rounds down a texel when the
// 4095 × 4099 product is formed in f32 before dividing by 4099.
#[test]
fn large_odd_flipbook_keeps_both_edges_on_the_selected_texel() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let strip = image::RgbaImage::from_fn(4099, 1, |x, _| {
        image::Rgba(match x {
            4095 => [0, 255, 0, 255],
            4096.. => [0, 0, 255, 255],
            _ => [255, 0, 0, 255],
        })
    });
    let image = rig
        .scene
        .add_sprite_image(&gpu.device, &gpu.queue, &sgl_3d::asset::Image::Rgba8(strip))
        .unwrap();
    let id = rig
        .scene
        .add_particle_pool(ParticlePool {
            image: Some(image),
            atlas: Some(sgl_3d::ParticleAtlas {
                columns: 4099,
                rows: 1,
                mode: sgl_3d::ParticleAtlasMode::Flipbook,
            }),
            size: 1.6,
            gravity: Vec3::ZERO,
            fade_out: 0.,
            ..pool(1)
        })
        .unwrap();
    rig.scene
        .step_particle_pool(id, 4095.5 / 4099., &[stationary(0., 1)])
        .unwrap();
    rig.render(0);
    let frame = rig.read(Composite);
    for x in [77, 96, 114] {
        let [r, g, b, _] = frame.at([x, 54]);
        assert!(r < 0.002 && g > 0.998 && b < 0.002, "{x}: {r} {g} {b}");
    }
}

// 4099 × 4099 = 16_801_801 exceeds f32's exact 24-bit integer range and
// rounds to 16_801_800, selecting cell 9_451_012 instead of 9_451_013 at
// age 0.5625 unless floor(t * count) avoids narrowing count to f32.
#[test]
fn large_grid_flipbook_selects_exact_cell_past_f32_precision() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let side = 4099u32;
    let mut sheet = image::RgbaImage::from_raw(side, side, vec![0; (side * side * 4) as usize])
        .expect("exact 4099x4099 RGBA buffer");
    for (cell, rgba) in [
        (9_451_012u32, [255, 0, 0, 255]),
        (9_451_013, [0, 255, 0, 255]),
        (9_451_014, [0, 0, 255, 255]),
    ] {
        sheet.put_pixel(cell % side, cell / side, image::Rgba(rgba));
    }
    let image = rig
        .scene
        .add_sprite_image(&gpu.device, &gpu.queue, &sgl_3d::asset::Image::Rgba8(sheet))
        .unwrap();
    let id = rig
        .scene
        .add_particle_pool(ParticlePool {
            image: Some(image),
            atlas: Some(sgl_3d::ParticleAtlas {
                columns: side,
                rows: side,
                mode: sgl_3d::ParticleAtlasMode::Flipbook,
            }),
            lifetime: 1.,
            size: 1.6,
            gravity: Vec3::ZERO,
            fade_out: 0.,
            ..pool(1)
        })
        .unwrap();
    rig.scene
        .step_particle_pool(id, 0.5625, &[stationary(0., 1)])
        .unwrap();
    rig.render(0);
    let frame = rig.read(Composite);
    for point in [[77, 54], [96, 54], [114, 54]] {
        let [r, g, b, _] = frame.at(point);
        assert!(
            r < 0.002 && g > 0.998 && b < 0.002,
            "{point:?}: {r} {g} {b}"
        );
    }
}

#[test]
fn random_cells_stay_with_births_through_retry_and_compaction() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.add_view(VIEW, Antialiasing::Off);
    rig.look_view(1, Pose::at(Vec3::X));
    let p = sheet_pool(&mut rig, 2);
    let id = rig
        .scene
        .add_particle_pool(ParticlePool {
            seed: u32::MAX,
            size: 0.5,
            atlas: Some(sgl_3d::ParticleAtlas {
                columns: 2,
                rows: 2,
                mode: sgl_3d::ParticleAtlasMode::RandomCell,
            }),
            ..p
        })
        .unwrap();
    rig.scene
        .step_particle_pool(id, 0.75, &[stationary(-3., 4)])
        .unwrap();
    rig.render(0);
    rig.scene
        .step_particle_pool(id, 0., &[-1., 0., 1., 2.].map(|x| stationary(x, 1)))
        .unwrap();
    rig.render_unfinished(1);
    rig.render_unsubmitted(1);
    rig.render(1);
    let image = rig.read(Composite);
    let cells = [71, 96, 120, 145].map(|x| image.at([x, 54]));
    assert!(cells.iter().any(|c| *c != cells[0]));
    for c in cells {
        assert!(QUADRANTS.iter().any(|rgb| c[..3] == *rgb));
    }
    rig.scene.step_particle_pool(id, 0.25, &[]).unwrap();
    rig.render_order(2, &[1, 0]);
    // New emissions append before survivors and displace every old slot.
    rig.scene
        .step_particle_pool(id, 0., &[stationary(-3., 4)])
        .unwrap();
    rig.render_order(3, &[1, 0]);
    for (view, xs) in [(0, [71, 96, 120, 145]), (1, [46, 71, 96, 120])] {
        let image = rig.read_view(view, Composite);
        assert_eq!(xs.map(|x| image.at([x, 54])), cells);
    }
}

#[test]
fn rotated_corner_reaches_the_view_past_an_unrotated_edge() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    // Right plane at x=3.88. A unit square centred at 4.45 starts
    // at 3.95 until turned, when its left corner reaches x=3.743.
    let id = square(
        &mut rig,
        ParticlePool {
            size: 1.,
            rotation: std::f32::consts::FRAC_PI_4,
            gravity: Vec3::ZERO,
            ..pool(1)
        },
    );
    rig.scene
        .step_particle_pool(id, 0., &[stationary(4.45, 1)])
        .unwrap();
    rig.render(0);
    assert_eq!(rig.read(Composite).value([191, 54]), 1.);
}

#[test]
fn invalid_appearance_never_claims_the_image() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let p = sheet_pool(&mut rig, 2);
    let grid = |columns, rows| {
        Some(sgl_3d::ParticleAtlas {
            columns,
            rows,
            mode: sgl_3d::ParticleAtlasMode::Flipbook,
        })
    };
    for invalid in [
        ParticlePool {
            rotation: f32::NAN,
            ..p
        },
        ParticlePool {
            angular_velocity: f32::INFINITY,
            ..p
        },
        ParticlePool {
            rotation_jitter: -1.,
            ..p
        },
        ParticlePool {
            angular_velocity_jitter: f32::NAN,
            ..p
        },
        ParticlePool {
            angular_velocity: f32::MAX,
            lifetime: 2.,
            ..p
        },
        ParticlePool {
            color_end: Some([-1.; 3]),
            ..p
        },
        ParticlePool {
            color_end: Some([f32::NAN; 3]),
            ..p
        },
        ParticlePool {
            image: None,
            atlas: grid(1, 1),
            ..p
        },
        ParticlePool {
            atlas: grid(0, 1),
            ..p
        },
        ParticlePool {
            atlas: grid(1, 0),
            ..p
        },
        ParticlePool {
            atlas: grid(3, 1),
            ..p
        },
        ParticlePool {
            atlas: grid(1, 3),
            ..p
        },
        ParticlePool {
            atlas: grid(u32::MAX, 2),
            ..p
        },
    ] {
        assert!(matches!(
            rig.scene.add_particle_pool(invalid),
            Err(SceneError::InvalidParticle)
        ));
    }
    rig.scene.remove_sprite_image(p.image.unwrap()).unwrap();
}
