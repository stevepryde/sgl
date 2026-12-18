//! A local linear wave field, its probes and the depth and motion it
//! supplies to two views. Excludes gameplay buoyancy and ocean waves.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::Pose,
    rig::{Rig, Shape, floor_gpu, gpu},
    temporal::VIEW,
};
use sgl_3d::{
    ShaderResourceId as Id, ShaderSource, WaterField, WaterImpulse, WaterSample,
    diagnostics::DiagnosticTarget as Target,
    glam::{Vec2, Vec3},
    settings::Antialiasing,
};

fn samples(r: &Rig, id: Id, points: &[[f32; 2]]) -> (f64, Vec<WaterSample>) {
    let device = &r.gpu.device;
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("floaters"),
        size: (points.len() * 16) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let (tx, rx) = std::sync::mpsc::channel();
    r.scene
        .sample_water(id, points, &mut encoder, &read, move |t, s| {
            tx.send((t, s.unwrap().to_vec())).unwrap();
        })
        .unwrap();
    r.gpu.queue.submit([encoder.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.try_recv().unwrap()
}

fn pulse(x: f32, z: f32) -> WaterImpulse {
    WaterImpulse {
        center: [x, z],
        height: 0.25,
        radius: 0.5,
    }
}

#[test]
fn two_views_retry_pause_and_reset_measure_submitted_displacement() {
    let Some(device) = floor_gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    r.add_view(VIEW, Antialiasing::Off);
    let id = r
        .scene
        .add_water_field(
            WaterField {
                foam: true,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    // The card follows cell (4,8) along the camera axis. Its depth
    // independently measures the crest returned by the floaters' batch.
    const GAUGE: &str = r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.z+=shader_vertex_0(ctx,1028u).x;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}
"#;
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "water gauge".into(),
                wgsl: GAUGE.into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    r.add_shaded(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 0.5),
        &[0; 16],
    );
    let gauge = |r: &Rig, h: f32, delta: f32| {
        for i in 0..2 {
            let depth = r.read_view(i, Target::Depth).at([96, 54])[0];
            assert!(
                (VIEW.near / depth - (4. - h)).abs() < 1e-4,
                "view {i}, depth {depth} height {h}"
            );
            let motion = r.read_view(i, Target::Motion).at([96, 54]);
            assert!(
                (motion[2] - delta).abs() < 0.001,
                "view {i} motion {motion:?} expected {delta}"
            );
        }
    };
    let crest = pulse(1.125, 2.125);
    let points = [crest.center, [1.375, 2.125], [1.625, 2.125], [1.125, 1.875]];
    r.render(0);
    r.scene.advance_water(id, 0.01, &[crest]).unwrap();
    r.render_unsubmitted(1);
    r.render_unfinished(2);
    r.render_order(3, &[1, 0]);
    let (t, probe) = samples(&r, id, &points);
    assert!((t - 0.01).abs() < 1e-7);
    assert!((probe[0].height - 0.25).abs() < 1e-6 && probe[0].foam > 0.);
    assert!((probe[1].height - 0.125).abs() < 1e-5 && probe[2].height.abs() < 1e-6);
    assert!(
        probe[1]
            .normal()
            .abs_diff_eq(Vec3::new(0.5, 1., 0.).normalize(), 1e-5)
    );
    assert!(
        probe[3]
            .normal()
            .abs_diff_eq(Vec3::new(0., 1., -0.5).normalize(), 1e-5)
    );
    gauge(&r, probe[0].height, 0.25);
    r.render(4);
    gauge(&r, 0.25, 0.);
    r.scene.set_water_foam(id, false).unwrap();
    r.views[0].input.camera_cut = true;
    r.render_order(5, &[0]);
    r.views[1].lens.size = [224, 126];
    r.render(6);
    let (paused, s) = samples(&r, id, &points);
    assert_eq!(t, paused);
    assert_eq!(s[0].foam, 0.);
    assert_eq!(s[0].height, probe[0].height);
    gauge(&r, 0.25, 0.);
    r.scene.reset_water(id).unwrap();
    r.render_unfinished(7);
    // A submitted trial is visible to the GPU, but until finish the last
    // published crest and its clock must remain paired, even on retry.
    let (still, old) = samples(&r, id, &points);
    assert_eq!(still, paused);
    assert_eq!(old[0].height, probe[0].height);
    r.render_unsubmitted(7);
    assert_eq!(samples(&r, id, &points).1[0].height, probe[0].height);
    r.render(8);
    gauge(&r, 0., 0.);
    let (t, s) = samples(&r, id, &points);
    assert_eq!(t, 0.);
    assert!(s.iter().all(|v| v.height == 0. && v.normal() == Vec3::Y));

    // Only the camera looking away renders while a new disturbance
    // propagates. The returning view must see the resulting displacement.
    r.look(Pose::at(Vec3::X * 20.));
    // The first sparse publish reuses the former crest's allocation.
    r.scene.advance_water(id, 0.01, &[pulse(30., 30.)]).unwrap();
    r.render_order(9, &[0]);
    assert_eq!(samples(&r, id, &points).1[0].height, 0.);
    r.scene
        .advance_water(id, 0.01, &[pulse(2.125, 2.125)])
        .unwrap();
    for _ in 0..20 {
        r.scene.advance_water(id, 0.01, &[]).unwrap();
    }
    r.render_order(10, &[0]);
    let (_, arriving) = samples(&r, id, &points);
    assert!(arriving[0].height.abs() > 0.001);
    r.look(Pose::at(Vec3::ZERO));
    r.views[0].input.camera_cut = true;
    r.render(11);
    gauge(&r, arriving[0].height, 0.);
}

#[test]
fn waves_reach_the_camera_at_the_long_wave_speed() {
    let Some(device) = gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    // No surface is visible as these propagate. Measure the outgoing
    // radial crest against distance = sqrt(g depth) * time in two basins.
    let origin = 8.0625;
    let mut fields = Vec::new();
    for depth in [1., 4.] {
        let id = r
            .scene
            .add_water_field(
                WaterField {
                    extent: 16.,
                    depth,
                    ..Default::default()
                },
                &[],
            )
            .unwrap();
        let dt = 0.009;
        r.scene
            .advance_water(id, dt, &[pulse(origin, origin)])
            .unwrap();
        for _ in 0..60 {
            r.scene.advance_water(id, dt, &[]).unwrap();
        }
        fields.push((id, depth));
    }
    r.render(0);
    let points: Vec<_> = (0..60)
        .flat_map(|i| {
            let d = i as f32 / 8.;
            [
                [origin + d, origin],
                [origin - d, origin],
                [origin, origin + d],
                [origin, origin - d],
            ]
        })
        .collect();
    for (id, depth) in fields {
        let (t, s) = samples(&r, id, &points);
        // The residual must be less than one tick for either depth.
        assert!((0.0..0.010001).contains(&(0.549 - t)));
        for ring in s.chunks_exact(4) {
            assert!(
                ring.iter()
                    .all(|v| (v.height - ring[0].height).abs() < 1e-5)
            );
        }
        let (index, peak) = s
            .iter()
            .step_by(4)
            .enumerate()
            .max_by(|a, b| a.1.height.total_cmp(&b.1.height))
            .unwrap();
        let expected = (9.81 * depth).sqrt() * (t as f32 - 0.01);
        // The initial pulse has finite width. Resolve the crest within
        // half that radius plus one cell of sampling uncertainty.
        assert!(
            peak.height > 0.005 && (index as f32 / 8. - expected).abs() < 0.375,
            "peak {peak:?} at {index}/8, expected {expected}"
        );
    }
}

#[test]
fn closed_wall_matches_a_mirror_source_and_does_not_leak() {
    let Some(device) = gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    let mask: Vec<_> = (0..128 * 128).map(|i| i % 128 == 64).collect();
    let field = WaterField {
        extent: 16.,
        ..Default::default()
    };
    let wall = r.scene.add_water_field(field, &mask).unwrap();
    let mirror = r.scene.add_water_field(field, &[]).unwrap();
    let free = r.scene.add_water_field(field, &[]).unwrap();
    let z = 8.0625;
    let a = pulse(7.0625, z);
    let b = pulse(8.9375, z);
    let both = [a, b];
    for id in [wall, mirror, free] {
        r.scene
            .advance_water(
                id,
                0.01,
                if id == mirror {
                    &both[..]
                } else {
                    std::slice::from_ref(&a)
                },
            )
            .unwrap();
        for _ in 0..42 {
            r.scene.advance_water(id, 0.01, &[]).unwrap();
        }
    }
    r.render(0);
    let line: Vec<_> = (0..128).map(|i| [(i as f32 + 0.5) / 8., z]).collect();
    let (_, w) = samples(&r, wall, &line);
    let (_, m) = samples(&r, mirror, &line);
    let (_, f) = samples(&r, free, &line);
    assert!(w[64..].iter().all(|s| s.height == 0.));
    assert!(f[65..].iter().any(|s| s.height > 0.01));
    assert!((0..64).any(|i| w[i].height - f[i].height > 0.01));
    for i in 0..64 {
        assert!((w[i].height - m[i].height).abs() < 1e-5);
    }
}

#[test]
fn rest_decay_long_step_and_reactivation() {
    let Some(device) = gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    // One isolated wet cell has no flux or dispersion. Its amplitude
    // can only decrease from dissipation.
    let mut mask = [true; 64];
    mask[18] = false;
    let desc = WaterField {
        resolution: 8,
        extent: 8.,
        ..Default::default()
    };
    r.add_static(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
    );
    r.render(0);
    let ordinary = r.display_rgba8();
    let id = r.scene.add_water_field(desc, &mask).unwrap();
    let p = [[2.5, 2.5]];
    // Opposite pulses cancel, exercising the stencil even at rest.
    let a = pulse(2.5, 2.5);
    let dt = r
        .scene
        .advance_water(
            id,
            30.,
            &[
                a,
                WaterImpulse {
                    height: -a.height,
                    ..a
                },
            ],
        )
        .unwrap();
    assert!(dt > 0. && dt < 1.);
    r.render_then(1, |r| {
        r.scene.advance_water(id, 0.01, &[pulse(2.5, 2.5)]).unwrap();
    });
    let (time, s) = samples(&r, id, &p);
    assert!((time - f64::from(dt)).abs() < 1e-6 && s[0].height == 0.);
    r.render(2);
    let (_, s) = samples(&r, id, &p);
    let initial = s[0].height;
    assert!(initial > 0.);
    r.scene.advance_water(id, 1., &[]).unwrap();
    r.render(3);
    assert!(
        ordinary == r.display_rgba8(),
        "an unbound field changed an ordinary draw"
    );
    let (_, s) = samples(&r, id, &p);
    assert!(s[0].height > 0. && s[0].height < initial);
    r.scene.remove_shader_resource(id).unwrap();
    assert!(r.scene.advance_water(id, 0.01, &[]).is_err());
    let fresh = r.scene.add_water_field(desc, &[]).unwrap();
    r.render(4);
    assert_eq!(samples(&r, fresh, &p).1[0].height, 0.);
}

#[test]
fn alternating_frame_times_damp_the_highest_basin_mode() {
    let Some(device) = gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Off, 0.);
    let id = r
        .scene
        .add_water_field(
            WaterField {
                resolution: 8,
                extent: 2.,
                depth: 2.,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    let points: Vec<_> = (0..64)
        .map(|i| [(i % 8) as f32 * 0.25 + 0.125, (i / 8) as f32 * 0.25 + 0.125])
        .collect();
    // Project the actual height grid onto the reflecting basin's (7,7)
    // cosine mode. This mode grows by 1.445 per cycle with variable dt.
    let mode = |r: &Rig| {
        let (time, cells) = samples(r, id, &points);
        let weight = |x: f32| (7. * std::f64::consts::PI * f64::from(x) / 2.).cos();
        let h = cells
            .iter()
            .zip(&points)
            .map(|(cell, &[x, z])| f64::from(cell.height) * weight(x) * weight(z))
            .sum::<f64>();
        (time, h)
    };
    let impulse = WaterImpulse {
        center: points[27],
        height: 0.001,
        radius: 0.125,
    };
    r.scene.advance_water(id, 0.01, &[impulse]).unwrap();
    r.render(0);
    let (start, mut previous) = mode(&r);
    assert!(previous.abs() > 0.0009);
    // Heights oscillate. Recover the envelope from two samples separated
    // by six ticks using the square-grid dispersion relation
    // sin(theta/2) = sqrt(2) * Courant * sin(7 pi/16).
    let courant = (9.81_f64 * 2.).sqrt() * 0.01 / 0.25;
    let phase = 12. * (2_f64.sqrt() * courant * (7. * std::f64::consts::PI / 16.).sin()).asin();
    let mut amplitude = previous.abs();
    for cycle in 0..20 {
        for (i, dt) in [0.028, 0.016, 0.016].into_iter().enumerate() {
            r.scene.advance_water(id, dt, &[]).unwrap();
            r.render(3 * cycle + i as u32 + 1);
        }
        let (time, h) = mode(&r);
        assert!((time - start - 0.06 * f64::from(cycle + 1)).abs() < 1e-6);
        let quadrature = (previous * (-0.06_f64).exp() - h * phase.cos()) / phase.sin();
        let next = h.hypot(quadrature);
        assert!(
            next > 0. && next < amplitude,
            "cycle {cycle}: {amplitude} -> {next}"
        );
        amplitude = next;
        previous = h;
    }
}

#[test]
fn resetting_one_field_preserves_the_other_fields_motion() {
    let Some(device) = floor_gpu() else { return };
    let mut r = Rig::new(&device, VIEW, Antialiasing::Taa, 0.);
    let ocean = r.scene.add_water_field(Default::default(), &[]).unwrap();
    let wake = r.scene.add_water_field(Default::default(), &[]).unwrap();
    let shader = r.scene.add_shader(ShaderSource {
        label: "combined waves".into(),
        wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.z+=shader_vertex_0(ctx,0u).x+shader_vertex_1(ctx,0u).x;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}
"#.into(),
    }.with_resources([ocean, wake])).unwrap();
    let card = Shape::card(Vec2::splat(1.5), 0., 1.);
    r.add_shaded(
        &card,
        Pose::at(Vec3::new(-1., 0., -4.)),
        0,
        (shader, 1.),
        &[0; 16],
    );
    let (_, right) = r.add_editable(&card, Pose::at(Vec3::new(1., 0., -4.)), 0);
    let crest = pulse(0.125, 0.125);
    r.scene.advance_water(wake, 0.01, &[crest]).unwrap();
    r.render(0);
    r.render(1);
    // The old and new sums are identical. Only the ocean's +0.25 m
    // is valid motion, and only for the established material.
    r.scene.reset_water(wake).unwrap();
    r.scene.advance_water(ocean, 0.01, &[crest]).unwrap();
    let mut material = r.scene.material(right[0]).unwrap();
    material.shader = Some(sgl_3d::MaterialShader {
        shader,
        displacement_bound: 1.,
    });
    r.scene
        .set_material(&device.queue, right[0], material)
        .unwrap();
    r.render(2);
    let motion = r.read(Target::Motion);
    for (x, expected) in [(69, 0.25), (123, 0.)] {
        let m = motion.at([x, 54]);
        assert!(
            m[3] == 1. && (m[2] - expected).abs() < 0.001,
            "x {x}: {m:?}"
        );
    }
    let mask = r.views[0]
        .view
        .diagnostic_target(Target::TemporalComposition)
        .unwrap();
    let data = sgl_3d::diagnostics::read(&device.device, &device.queue, mask.texture(), 1);
    assert_eq!(data[54 * 192 + 69], 255);
    r.render(3);
    assert!(
        r.views[0]
            .view
            .diagnostic_target(Target::TemporalComposition)
            .is_none()
    );
}

// An unlit card reads the public texture. Each pixel addresses one cell,
// checked against a brute-force search independent of the GPU envelope.
#[test]
fn water_shore_tracks_nearest_solid_on_mask_edits() {
    let Some(g) = floor_gpu() else { return };
    let mut r = Rig::new(&g, VIEW, Antialiasing::Off, 0.);
    const N: usize = 23;
    let field = r
        .scene
        .add_water_field(
            WaterField {
                resolution: N as u32,
                extent: 11.5,
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    assert!(r.scene.water_shore(field).unwrap().is_none());
    let mut mask = vec![false; N * N];
    r.scene.set_water_obstacles(field, &mask).unwrap();
    let shore = r.scene.water_shore(field).unwrap().unwrap();
    let shader = r
        .scene
        .add_shader(
            ShaderSource {
                label: "shore gauge".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.emission=vec3f(shader_input_0(vec2u(ctx.pixel)-vec2u(80,40)).x);
 return out;
}"#
                .into(),
            }
            .with_resources([shore]),
        )
        .unwrap();
    let (card, materials) = r.add_shaded(
        &Shape::card(Vec2::splat(8.), 0., 0.),
        Pose::at(-Vec3::Z * 3.),
        0,
        (shader, 0.),
        &[0; 16],
    );
    for (frame, points) in [
        vec![],
        vec![(0, 22), (1, 1), (16, 4), (9, 12), (17, 17), (22, 0)],
        vec![(5, 0), (5, 18), (5, 16), (5, 3), (22, 22)],
    ]
    .into_iter()
    .enumerate()
    {
        mask.fill(false);
        for &(x, y) in &points {
            mask[y * N + x] = true;
        }
        r.scene.set_water_obstacles(field, &mask).unwrap();
        r.render(frame as u32);
        let image = r.read(Target::Composite);
        for y in 0..N {
            for x in 0..N {
                let expected = points
                    .iter()
                    .map(|&(i, j)| (x.abs_diff(i) as f32).hypot(y.abs_diff(j) as f32))
                    .fold((N as f32) * 2f32.sqrt(), f32::min)
                    * 0.5;
                let value = image.at([80 + x as u32, 40 + y as u32])[0];
                assert!(
                    (value - expected).abs() < 0.018,
                    "{frame} ({x},{y}): {value} vs {expected}"
                );
            }
        }
    }
    assert!(matches!(
        r.scene.set_water_obstacles(field, &[]),
        Err(sgl_3d::SceneError::ShaderResourceInUse)
    ));
    assert!(r.scene.remove_shader_resource(shore).is_err());
    for m in materials {
        let mut mat = r.scene.material(m).unwrap();
        mat.shader = None;
        r.scene.set_material(&g.queue, m, mat).unwrap();
    }
    r.remove(card);
    r.render(3);
    r.scene.remove_shader(shader).unwrap();
    r.scene.set_water_obstacles(field, &[]).unwrap();
    assert!(r.scene.water_shore(field).unwrap().is_none());
    r.scene.remove_shader_resource(field).unwrap();
}
