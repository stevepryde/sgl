//! Material edits at identical depth, through the public frame boundary.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::geometry::Pose;
use scenario::rig::{Rig, Shape, gpu};
use scenario::temporal::{DEPTH, SETTLE, VIEW, card, grating};
use sgl_3d::diagnostics::DiagnosticTarget::{Antialiased, Composite, TemporalComposition};
use sgl_3d::glam::{Vec2, Vec3};
use sgl_3d::settings::{
    AmbientOcclusionQuality, Antialiasing, ScreenSpaceReflections, WorldSpaceReflections,
};
use sgl_3d::{DirectionalLight, Mobility, ToonShading};

#[test]
fn mixed_draws_preserve_pbr_and_both_blend_modes() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.views[0].input.directional_lights[0] = Some(DirectionalLight::default());
    let ids = [-1., 1.].map(|x| {
        let id = rig
            .add_editable(&card(), Pose::at(Vec3::new(x, 0., -DEPTH)), 0)
            .1[0];
        let mut m = rig.scene.material(id).unwrap();
        m.unlit = false;
        m.specular = 0.;
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
        id
    });
    rig.render(0);
    let plain = rig.read(Composite);
    let mut m = rig.scene.material(ids[0]).unwrap();
    m.toon = Some(ToonShading::default());
    for (frame, blend) in [None, Some(false), Some(true)].into_iter().enumerate() {
        if let Some(keeps_specular) = blend {
            m.base[3] = 0.5;
            m.alpha = sgl_3d::AlphaMode::Blend {
                receives_screen_space_reflections: false,
                keeps_specular,
            };
        }
        rig.scene.set_material(&gpu.queue, ids[0], m).unwrap();
        rig.render(frame as u32 + 1);
        let mixed = rig.read(Composite);
        let lit = mixed.at([71, 54])[0];
        let expected = if blend.is_some() { 0.1 } else { 0.2 };
        assert!((lit - expected).abs() < 0.001, "{blend:?} {lit}");
        assert!(plain.at([121, 54])[0] > 0.49);
        for y in 40..68 {
            for x in 101..145 {
                assert_eq!(plain.at([x, y]), mixed.at([x, y]));
            }
        }
    }
}

#[test]
fn subpixel_edits_survive_abandonment_and_retire_on_submission() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, 0.);
    rig.views[0].input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(-0.96, 0., -0.28),
        ..Default::default()
    });
    let (_, ids) = rig.add_placed_as(
        &grating(),
        Pose::at(-Vec3::Z * DEPTH),
        0,
        false,
        Mobility::Static,
    );
    rig.add_static(&card(), Pose::at(Vec3::new(2., 0., -DEPTH)), 0);
    let edit = |rig: &mut Rig, tint: Option<f32>| {
        for &id in &ids[1..] {
            let mut m = rig.scene.material(id).unwrap();
            m.unlit = false;
            m.specular = 0.;
            m.toon = tint.map(|value| ToonShading {
                shadow_tint: [value; 3],
                ..Default::default()
            });
            rig.scene.set_material(&gpu.queue, id, m).unwrap();
        }
    };
    edit(&mut rig, None);
    let mut frame = 0;
    let middle = || (50..58).flat_map(|y| (86..106).map(move |x| [x, y]));
    for tint in [Some(0.2), Some(0.8), None] {
        for _ in 0..SETTLE {
            rig.render(frame);
            frame += 1;
        }
        let history = rig.read(Antialiased);
        let before = rig.read(Composite);
        assert!(middle().any(|p| (history.at(p)[0] - before.at(p)[0]).abs() > 0.002));
        edit(&mut rig, tint);
        rig.render_unsubmitted(frame);
        rig.render(frame);
        frame += 1;
        let current = rig.read(Composite);
        let resolved = rig.read(Antialiased);
        let mask = rig.read(TemporalComposition);
        assert_eq!(mask.at([145, 54])[0], 0., "unaffected sibling");
        for p in middle() {
            assert_eq!(
                resolved.at(p)[..3],
                current.at(p)[..3],
                "{p:?} after {tint:?}"
            );
        }
        assert!(middle().any(|p| mask.at(p)[0] > 0.99));
        edit(&mut rig, tint.map(|v| v + 0.0001));
        rig.render(frame);
        frame += 1;
        // A frame with no remaining writers can release the mask entirely.
        if rig.views[0]
            .view
            .diagnostic_target(TemporalComposition)
            .is_some()
        {
            let retired = rig.read(TemporalComposition);
            assert!(middle().all(|p| retired.at(p)[0] == 0.));
        }
    }
}

// Outside the volume, both GI paths see the same known hemisphere.
// Only a full-strength material should request deferred irradiance.
#[test]
fn reduced_screen_ao_samples_indirect_inline() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let view = &mut rig.views[0];
    view.settings.dynamic_gi = sgl_3d::settings::DynamicGiQuality::High;
    view.settings.diagnostics.capture_dynamic_gi_light = true;
    view.input.hemisphere_light = sgl_3d::HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: std::f32::consts::PI,
    };
    // The first active sun is behind the card. It adds no direct light,
    // but its coloured shadow must survive both ambient paths.
    view.input.directional_lights[1] = Some(DirectionalLight {
        direction: Vec3::Z,
        ..Default::default()
    });
    let volume = sgl_3d::DynamicGiVolume {
        origin: Vec3::splat(20.),
        spacing: Vec3::ONE,
        probes: [4; 3],
    };
    rig.scene
        .set_dynamic_gi_volumes(&gpu.device, &[volume])
        .unwrap();
    for (x, a) in [(-1., 0.), (0., 0.5), (1., 1.)] {
        let shape = Shape::card(Vec2::splat(0.8), 0., 0.5);
        let id = rig
            .add_placed_as(
                &shape,
                Pose::at(Vec3::new(x, 0., -DEPTH)),
                0,
                false,
                Mobility::Static,
            )
            .1[0];
        let mut m = rig.scene.material(id).unwrap();
        m.unlit = false;
        m.specular = 0.;
        m.toon = Some(ToonShading {
            shadow_tint: [0.4, 0.6, 1.],
            diffuse_ao_strength: a,
            ..Default::default()
        });
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
    }
    rig.render(0);
    let lit = rig.read(Composite);
    let gi = rig.read(sgl_3d::diagnostics::DiagnosticTarget::DynamicGiLight);
    for x in [71, 96, 121] {
        let p = [x, 54];
        for (channel, expected) in [0.2, 0.3, 0.5].into_iter().enumerate() {
            assert!(
                (lit.at(p)[channel] - expected).abs() < 0.005,
                "{p:?} {:?}",
                lit.at(p)
            );
        }
        assert_eq!(gi.at(p)[0] > 0.9, x == 121, "{p:?} {:?}", gi.at(p));
    }
}

// Look through a narrow opening between two nearer cards. The receiver
// sees less than half the hemisphere here, so screen visibility wins over
// the half-strength black occlusion map when both apply.
#[test]
fn completed_colour_keeps_material_occlusion_at_every_screen_strength() {
    use sgl_3d::asset::{Image, MaterialTexture};
    use sgl_3d::diagnostics::DiagnosticTarget::AmbientOcclusion;
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.views[0].input.hemisphere_light = sgl_3d::HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: std::f32::consts::PI,
    };
    let mut asset = Shape::card(Vec2::splat(4.), 0., 1.).asset(0);
    asset.images.push(Image::Rgba8(image::RgbaImage::from_pixel(
        1,
        1,
        image::Rgba([0, 255, 255, 255]),
    )));
    let m = &mut asset.materials[0];
    m.unlit = false;
    m.specular = 0.;
    m.base = [1., 0.25, 0.25, 1.];
    m.occlusion_texture = Some(MaterialTexture::new(0));
    m.mr_texture = m.occlusion_texture;
    m.occlusion_strength = 0.5;
    let ids = rig.scene.add_asset(&gpu.device, &gpu.queue, asset).unwrap();
    let mut instance = sgl_3d::InstanceState::new(ids.model);
    instance.pose = Pose::at(-Vec3::Z * 2.).matrix();
    rig.scene
        .add_instance(&gpu.device, &gpu.queue, instance, Mobility::Static)
        .unwrap();
    for x in [-1.05, 1.05] {
        rig.add_static(
            &Shape::card(Vec2::new(2., 4.), 0., 0.),
            Pose::at(Vec3::new(x, 0., -1.8)),
            0,
        );
    }
    let id = ids.materials[0];
    let p = [96, 54];
    let sample = |rig: &mut Rig, quality, strength: Option<f32>| {
        let mut m = rig.scene.material(id).unwrap();
        m.toon = strength.map(|diffuse_ao_strength| ToonShading {
            diffuse_ao_strength,
            ..Default::default()
        });
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
        rig.views[0].settings.ambient_occlusion = quality;
        rig.views[0].input.camera_cut = true;
        rig.render(0);
        if quality != AmbientOcclusionQuality::Off {
            let visibility = rig.read(AmbientOcclusion).at(p)[0];
            assert!(visibility < 0.45, "screen visibility {visibility}");
        }
        Vec3::from_slice(&rig.read(Composite).at(p)[..3])
    };
    for quality in [AmbientOcclusionQuality::Off, AmbientOcclusionQuality::High] {
        let physical = sample(&mut rig, quality, None);
        let [zero, half, full] = [0., 0.5, 1.].map(|a| sample(&mut rig, quality, Some(a)));
        assert!(
            full.abs_diff_eq(physical, 0.001),
            "{quality:?} {full} vs {physical}"
        );
        assert!(
            zero.abs_diff_eq(Vec3::new(0.753, 0.188, 0.188), 0.001),
            "{quality:?} {zero}"
        );
        assert!(
            half.abs_diff_eq((zero + full) * 0.5, 0.004),
            "{quality:?} {zero} {half} {full}"
        );
        if quality == AmbientOcclusionQuality::Off {
            assert!(
                zero.abs_diff_eq(full, 0.001) && half.abs_diff_eq(full, 0.001),
                "{zero} {half} {full}"
            );
        } else {
            assert!(
                zero.cmpgt(half).all() && half.cmpgt(full).all(),
                "{zero} {half} {full}"
            );
        }
    }
    // With deferred GI active and red-only hemisphere fill outside the volume,
    // reduced strengths must still match deferred strength 1 when screen AO is off.
    rig.views[0].settings.ambient_occlusion = AmbientOcclusionQuality::Off;
    rig.views[0].settings.dynamic_gi = sgl_3d::settings::DynamicGiQuality::Low;
    rig.views[0].input.hemisphere_light = sgl_3d::HemisphereLight {
        sky_color: [1., 0., 0.],
        ground_color: [1., 0., 0.],
        intensity: std::f32::consts::PI,
    };
    rig.scene
        .set_dynamic_gi_volumes(
            &gpu.device,
            &[sgl_3d::DynamicGiVolume {
                origin: Vec3::splat(20.),
                spacing: Vec3::ONE,
                probes: [4; 3],
            }],
        )
        .unwrap();
    let [red_zero, red_half, red_full] =
        [0., 0.5, 1.].map(|a| sample(&mut rig, AmbientOcclusionQuality::Off, Some(a)));
    assert!(
        red_zero.abs_diff_eq(red_full, 0.002) && red_half.abs_diff_eq(red_full, 0.002),
        "deferred red fill: {red_zero} {red_half} {red_full}"
    );
    // With green-only shadow tint under a back-facing sun and metallic multiple
    // scattering, red carries only multiple scattering and must stay unchanged
    // across diffuse_ao_strength when screen AO is off.
    rig.views[0].settings.dynamic_gi = sgl_3d::settings::DynamicGiQuality::Off;
    rig.views[0].input.hemisphere_light = sgl_3d::HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: std::f32::consts::PI,
    };
    rig.views[0].input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::Z,
        ..Default::default()
    });
    let mut tinted = |a: f32| {
        let mut m = rig.scene.material(id).unwrap();
        m.base = [1.; 4];
        m.metallic = 0.2;
        m.roughness = 1.;
        m.specular = 1.;
        m.toon = Some(ToonShading {
            shadow_tint: [0., 1., 0.],
            diffuse_ao_strength: a,
            ..Default::default()
        });
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
        rig.views[0].input.camera_cut = true;
        rig.render(0);
        Vec3::from_slice(&rig.read(Composite).at(p)[..3])
    };
    let [ms_zero, ms_half, ms_full] = [0., 0.5, 1.].map(&mut tinted);
    assert!(
        ms_full.x > 0.01,
        "expected red multiple scattering: {ms_full}"
    );
    assert!(
        ms_zero.abs_diff_eq(ms_full, 0.002) && ms_half.abs_diff_eq(ms_full, 0.002),
        "tinted multiscatter: {ms_zero} {ms_half} {ms_full}"
    );
}

// Only the mirror is in view. A sun behind it illuminates two off-camera
// white panels facing the mirror, at normal incidence and without specular.
#[test]
fn world_reflections_follow_the_last_toon_material() {
    let Some(gpu) = gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let view = &mut rig.views[0];
    view.settings.screen_space_reflections = ScreenSpaceReflections::Full;
    view.settings.world_space_reflections = WorldSpaceReflections::All;
    view.input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::Z,
        ..Default::default()
    });
    let mirror = rig
        .add_editable(
            &Shape::card(Vec2::splat(6.), 0., 1.),
            Pose::at(-2. * Vec3::Z),
            0,
        )
        .1[0];
    let mut m = rig.scene.material(mirror).unwrap();
    m.unlit = false;
    m.metallic = 1.;
    m.roughness = 0.045;
    rig.scene.set_material(&gpu.queue, mirror, m).unwrap();
    let panels = [-3., 3.].map(|x| {
        let pose = Pose {
            position: Vec3::new(x, 0., 1.),
            yaw: std::f32::consts::PI,
        };
        let id = rig
            .add_placed_as(
                &Shape::card(Vec2::splat(6.), 0., 1.),
                pose,
                0,
                false,
                Mobility::Static,
            )
            .1[0];
        let mut m = rig.scene.material(id).unwrap();
        m.unlit = false;
        m.specular = 0.;
        rig.scene.set_material(&gpu.queue, id, m).unwrap();
        id
    });
    let mut reflect = |toon| {
        let mut m = rig.scene.material(panels[0]).unwrap();
        m.toon = toon;
        rig.scene.set_material(&gpu.queue, panels[0], m).unwrap();
        rig.views[0].input.camera_cut = true;
        rig.render(0);
        let image = rig.read(Composite);
        [64, 128].map(|x| Vec3::from_slice(&image.at([x, 54])[..3]))
    };
    let plain = reflect(None);
    let mixed = reflect(Some(ToonShading::default()));
    let restored = reflect(None);
    assert!(plain.iter().all(|c| c.min_element() > 0.9), "{plain:?}");
    assert!(
        mixed[0].abs_diff_eq(plain[0] * 0.4, 0.002),
        "{plain:?} {mixed:?}"
    );
    assert_eq!(mixed[1], plain[1]);
    assert_eq!(restored, plain);
}
