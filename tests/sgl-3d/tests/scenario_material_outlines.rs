//! Projected contours and history through the public camera and scene APIs.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::Pose,
    rig::{Rig, Shape, gpu},
    temporal::VIEW,
};
use sgl_3d::{
    InstanceState, MaterialOutline, Mobility, PlanarReflector,
    asset::Asset,
    deformation::{Influence, MorphDelta, MorphTarget},
    diagnostics::DiagnosticTarget::{Composite, Motion, TemporalComposition},
    glam::{Mat4, Vec2, Vec3, camera},
    settings::{Antialiasing, PlanarReflections, SceneResolution},
};

fn ink() -> MaterialOutline {
    MaterialOutline {
        color: [3., 0., 0.],
        min_pixels: 8.,
        max_pixels: 8.,
        ..Default::default()
    }
}
fn cube() -> Asset {
    let mut asset = Shape::card(Vec2::ONE, 0., 0.25).asset(0);
    asset.materials[0].double_sided = false;
    asset.materials[0].outline = Some(ink());
    let m = &mut asset.meshes[0];
    m.vertices.extend_from_within(..);
    for (i, v) in m.vertices.iter_mut().enumerate() {
        v.position[2] = if i < 4 { 0.5 } else { -0.5 };
    }
    m.indices.extend([4, 6, 5, 4, 7, 6]);
    for i in 0..4 {
        let j = (i + 1) % 4;
        m.indices.extend([i, i + 4, j, j, i + 4, j + 4]);
    }
    asset
}

#[test]
fn occlusion_keeps_exposed_ink_and_hides_it_behind_a_nearer_wall() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.views[0].settings.occlusion_culling = true;
    rig.add_model(cube(), Pose::at(-4. * Vec3::Z));
    // Perspective focal length ~99. The nearest cube edge projects
    // 14.1 pixels right of centre, ink reaches a further 5.66.
    let wall = rig.add_static(
        &Shape::card(Vec2::new(1., 2.), 0., 0.6),
        Pose::at(-3. * Vec3::Z),
        0,
    );
    for frame in 0..3 {
        rig.render(frame);
        let c = rig.read(Composite);
        assert!(c.at([109, 54])[0] > 0.55);
        assert!(c.at([114, 54])[0] > 2.9);
        assert_eq!(c.at([117, 54])[0], 0.);
    }
    rig.place(wall, Pose::at(Vec3::new(0.3, 0., -3.)));
    rig.render(3);
    assert!((rig.read(Composite).at([114, 54])[0] - 0.6).abs() < 0.002);
}

fn ortho(rig: &mut Rig) {
    rig.views[0].input.camera.projection =
        camera::rh::proj::directx::orthographic(-6., 6., -3.375, 3.375, 20., 0.1);
}

#[test]
fn offscreen_base_reaches_the_view_at_both_render_scales() {
    let Some(gpu) = gpu() else { return };
    for ceiling in [8., f32::MAX] {
        let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
        ortho(&mut rig);
        // 16 pixels per metre, left edge two pixels beyond the right plane.
        let mut asset = cube();
        // The minimum still sets the visible width when a ceiling too large
        // to multiply into a frustum plane makes culling conservative.
        asset.materials[0].outline.as_mut().unwrap().max_pixels = ceiling;
        rig.add_model(asset, Pose::at(Vec3::new(6.625, 0., -4.)));
        for (frame, res) in [SceneResolution::Full, SceneResolution::Half]
            .into_iter()
            .enumerate()
        {
            rig.views[0].settings.scene_resolution = res;
            rig.render(frame as u32);
            let c = rig.read(Composite);
            let [w, h] = c.size;
            assert!(c.at([w - 1, h / 2])[0] > 2.9);
            assert_eq!(c.at([w - 5, h / 2])[0], 0.);
        }
    }
}

#[test]
fn ink_edits_keep_vacated_reach_through_a_discarded_frame() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, 0.);
    let ids = rig
        .scene
        .add_asset(&gpu.device, &gpu.queue, cube())
        .unwrap();
    let state = InstanceState {
        pose: Mat4::from_translation(-4. * Vec3::Z),
        ..InstanceState::new(ids.model)
    };
    rig.scene
        .add_instance(&gpu.device, &gpu.queue, state, Mobility::Static)
        .unwrap();
    rig.render(0);
    rig.render(1);
    let id = ids.materials[0];
    let mut m = rig.scene.material(id).unwrap();
    for (i, outline) in [None, Some(ink())].into_iter().enumerate() {
        m.outline = outline;
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
        let frame = 2 + i as u32 * 2;
        rig.render_unsubmitted(frame);
        rig.render(frame);
        let mask = rig.read(TemporalComposition);
        assert!(mask.at([114, 54])[0] > 0.99);
        assert_eq!(mask.at([128, 54])[0], 0.);
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
        rig.render(frame + 1);
        if rig.views[0]
            .view
            .diagnostic_target(TemporalComposition)
            .is_some()
        {
            assert_eq!(rig.read(TemporalComposition).at([114, 54])[0], 0.);
        }
    }
}

#[test]
fn an_ink_edit_follows_motion_before_the_next_finished_frame() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, 0.);
    let ids = rig
        .scene
        .add_asset(&gpu.device, &gpu.queue, cube())
        .unwrap();
    let at = |x| InstanceState {
        pose: Mat4::from_translation(Vec3::new(x, 0., -4.)),
        ..InstanceState::new(ids.model)
    };
    let instance = rig
        .scene
        .add_instance(&gpu.device, &gpu.queue, at(-1.5), Mobility::Moving)
        .unwrap();
    rig.render(0);
    rig.render(1);
    let mut m = rig.scene.material(ids.materials[0]).unwrap();
    m.outline.as_mut().unwrap().color = [0., 3., 0.];
    rig.scene
        .set_material(&gpu.queue, ids.materials[0], m)
        .unwrap();
    rig.render_unsubmitted(2);
    rig.scene
        .set_instance(&gpu.queue, instance, at(1.5))
        .unwrap();
    rig.render(2);
    let mask = rig.read(TemporalComposition);
    // The outer base edges lie 99 * 2 / 3.5 = 56.6 pixels from centre.
    // Sample only the padded rim of each bound, and the gap in between.
    for x in [36, 155] {
        assert!(mask.at([x, 54])[0] > 0.99, "x={x}");
    }
    assert_eq!(mask.at([96, 54])[0], 0.);
}

#[test]
fn position_only_morph_turns_ink_at_fixed_xy_and_joint_motion_adds_to_it() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    ortho(&mut rig);
    let mut sheet = Shape::card(Vec2::splat(2.), 0., 0.25).asset(0);
    sheet.materials[0].outline = Some(ink());
    sheet.materials[0].double_sided = false;
    let mesh = &mut sheet.meshes[0];
    mesh.indices.reverse();
    // A back face z=x becomes z=y. Under orthographic projection its
    // extrusion rotates from +X to +Y with every source vertex fixed in XY.
    let deltas = mesh
        .vertices
        .iter_mut()
        .map(|v| {
            let [x, y, _] = v.position;
            v.position[2] = x;
            MorphDelta {
                position: [0., 0., y - x],
                normal: [0.; 3],
                tangent: [0.; 3],
            }
        })
        .collect();
    mesh.deformation
        .morph_targets
        .push(MorphTarget { weight: 0, deltas });
    mesh.deformation.influences = vec![
        Influence {
            joints: [0; 4],
            weights: [1., 0., 0., 0.]
        };
        4
    ];
    let id = rig.add_model(sheet, Pose::at(-4. * Vec3::Z));
    for (frame, (x, w, dx, dy)) in [
        (0., 0., 0., 0.),
        (0., 1., -8., -8.),
        (0.25, 1., 4., 0.),
        (0.25, 1., 0., 0.),
    ]
    .into_iter()
    .enumerate()
    {
        rig.scene
            .set_instance_deformation(&gpu.queue, id, &[Mat4::from_translation(x * Vec3::X)], &[w])
            .unwrap();
        if frame == 1 {
            rig.render_unsubmitted(1);
        }
        rig.render(frame as u32);
        let p = [96, 54];
        assert!(rig.read(Composite).at(p)[0] > 2.9);
        let m = rig.read(Motion).at(p);
        assert!(
            (m[0] * 192. - dx).abs() < 0.03 && (m[1] * 108. - dy).abs() < 0.03,
            "frame {frame}: {m:?}"
        );
    }
}

#[test]
fn reflected_camera_places_ink_behind_the_mirror() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.views[0].settings.planar_reflections = PlanarReflections::Full;
    let center = -4. * Vec3::Z;
    let plane = rig
        .scene
        .add_planar_reflector(PlanarReflector::new(center, Vec3::Z))
        .unwrap();
    let (_, id) = rig.add_emissive(Vec2::new(4., 3.), [0.; 3], Pose::at(center));
    let mut m = rig.scene.material(id).unwrap();
    m.base = [1.; 4];
    m.metallic = 1.;
    m.roughness = 0.;
    m.unlit = false;
    m.double_sided = false;
    m.planar_reflector = Some(plane);
    rig.scene.set_material(&gpu.queue, id, m).unwrap();
    rig.add_model(cube(), Pose::at(2. * Vec3::Z));
    rig.render(0);
    let c = rig.read(Composite);
    // Virtual centre at z=-10. The 0.5 m half-width projects to 5.2
    // pixels, with another 5.66 pixels of horizontal ink.
    assert!(c.at([104, 54])[0] > 2., "{:?}", c.at([104, 54]));
    assert!(c.at([96, 54])[0] < 0.4);
    assert!(c.at([111, 54])[0] < 0.05);
}

#[test]
fn unclamped_width_halves_with_distance_and_clamps_in_output_pixels() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    // The right corners lie at (0, ±1, -depth). A metre along
    // (1,0,-1)/sqrt(2) shifts x by focal_length/(depth*sqrt(2))
    // pixels. Their y offsets have opposite signs and 1/depth that size.
    let mut panel = Shape::card(Vec2::splat(2.), 0., 0.).asset(0);
    panel.materials[0].double_sided = false;
    panel.materials[0].outline = Some(MaterialOutline {
        width: 0.6,
        min_pixels: 3.,
        max_pixels: 16.,
        ..ink()
    });
    let mesh = &mut panel.meshes[0];
    mesh.indices.reverse();
    for v in &mut mesh.vertices {
        v.position[0] -= 1.;
        v.position[2] = v.position[0];
    }
    let id = rig.add_model(panel, Pose::at(-4. * Vec3::Z));
    for (frame, depth) in [2., 4., 8., 16., 24.].into_iter().enumerate() {
        let mut state = *rig.scene.instance(id).unwrap();
        state.pose = Mat4::from_translation(-depth * Vec3::Z);
        rig.scene.set_instance(&gpu.queue, id, state).unwrap();
        rig.render(frame as u32);
        let horizontal = 0.6 * std::f32::consts::FRAC_1_SQRT_2 / VIEW.pixel_metres(depth);
        let diagonal = horizontal.hypot(horizontal / depth);
        let expected = horizontal * (diagonal.clamp(3., 16.) / diagonal);
        let c = rig.read(Composite);
        let end = (96..128).take_while(|&x| c.at([x, 54])[0] > 2.).count();
        assert!(
            (end as f32 - expected).abs() < 0.55,
            "depth {depth}, end {end} expected {expected}"
        );
    }
}

#[test]
fn fade_and_mask_coverage_remove_only_visible_ink() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let ids = rig
        .scene
        .add_asset(&gpu.device, &gpu.queue, cube())
        .unwrap();
    let state = InstanceState {
        pose: Mat4::from_translation(-4. * Vec3::Z),
        ..InstanceState::new(ids.model)
    };
    let id = rig
        .scene
        .add_instance(&gpu.device, &gpu.queue, state, Mobility::Moving)
        .unwrap();
    let mut material = rig.scene.material(ids.materials[0]).unwrap();
    let mut draw = |rig: &mut Rig, frame, alpha, cutoff: Option<f32>| {
        material.alpha = cutoff.map_or(sgl_3d::AlphaMode::Opaque, |cutoff| {
            sgl_3d::AlphaMode::Mask { cutoff }
        });
        rig.scene
            .set_material(&gpu.queue, ids.materials[0], material)
            .unwrap();
        rig.scene
            .set_instance_material_override(
                &gpu.queue,
                id,
                Some(sgl_3d::MaterialOverride {
                    alpha,
                    ..Default::default()
                }),
            )
            .unwrap();
        rig.render(frame);
        rig.read(Composite).at([114, 54])[0]
    };
    assert!(draw(&mut rig, 0, 1., None) > 2.);
    assert_eq!(draw(&mut rig, 1, 0.6, None), 0.);
    assert!(draw(&mut rig, 2, 0.6, Some(0.5)) > 2.);
    assert_eq!(draw(&mut rig, 3, 0.6, Some(0.7)), 0.);
}

#[test]
fn large_local_deforming_mesh_scaled_down_expands_without_overflow() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let mut asset = cube();
    let mesh = &mut asset.meshes[0];
    let scale = 1e10f32;
    for v in &mut mesh.vertices {
        for c in &mut v.position {
            *c *= scale;
        }
    }
    mesh.deformation.influences = vec![
        sgl_3d::deformation::Influence {
            joints: [0; 4],
            weights: [1., 0., 0., 0.],
        };
        mesh.vertices.len()
    ];
    let ids = rig.scene.add_asset(&gpu.device, &gpu.queue, asset).unwrap();
    let pose = Mat4::from_translation(-4. * Vec3::Z) * Mat4::from_scale(Vec3::splat(scale.recip()));
    let id = rig
        .scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState {
                pose,
                ..InstanceState::new(ids.model)
            },
            Mobility::Moving,
        )
        .unwrap();
    rig.scene
        .set_instance_deformation(&gpu.queue, id, &[Mat4::IDENTITY], &[])
        .unwrap();
    rig.render(0);
    let c = rig.read(Composite);
    assert!(c.at([114, 54])[0] > 2., "{:?}", c.at([114, 54]));
}
