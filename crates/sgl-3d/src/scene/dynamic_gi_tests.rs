//! Dynamic GI sky visibility in reflection completion.
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, DynamicGiQuality, Settings};
use crate::shading::gbuffer;
use crate::{
    Backdrop, Camera, DynamicGiVolume, EnvironmentId, FrameInput, HemisphereLight, InstanceState,
    Mobility, Scene, test_support,
};
use glam::{Mat4, Vec3};

const SIZE: [u32; 2] = [16, 16];

type Gpu<'a> = (&'a wgpu::Device, &'a wgpu::Queue);

fn settings() -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        ambient_occlusion: settings::AmbientOcclusionQuality::Off,
        screen_space_reflections: settings::ScreenSpaceReflections::Off,
        world_space_reflections: settings::WorldSpaceReflections::Off,
        dynamic_gi: DynamicGiQuality::Off,
        // `centre` reads a deferred pixel's sky visibility in the light
        // completion keeps.
        diagnostics: settings::Diagnostics {
            capture_dynamic_gi_light: true,
            ..Default::default()
        },
        ..Settings::default()
    }
}

/// A camera at the origin looking down -Z, with no light, fill or
/// environment.
fn input() -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.hemisphere_light = HemisphereLight {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
    };
    input
}

/// An environment of uniform radiance `radiance`.
fn uniform_environment((device, queue): Gpu, scene: &mut Scene, radiance: f32) -> EnvironmentId {
    let texel: Vec<u8> = [radiance, radiance, radiance, 1.]
        .iter()
        .flat_map(|&value| test_support::to_half(value).to_le_bytes())
        .collect();
    scene
        .add_environment(device, queue, &test_support::environment([255; 4], &texel))
        .unwrap()
}

/// A probe of uniform radiance `radiance` whose influence spans 40 metres
/// about the origin, reflecting at infinity.
fn probe(radiance: f32) -> crate::BakedSpecularProbe {
    let face_size = 64;
    let texels: usize = (0..7)
        .map(|level| ((face_size >> level) as usize).pow(2) * 6)
        .sum();
    let half = test_support::to_half(radiance);
    crate::BakedSpecularProbe {
        center: Vec3::ZERO,
        world_to_local: Mat4::IDENTITY,
        influence: crate::SpecularProbeBox {
            min: Vec3::splat(-20.),
            max: Vec3::splat(20.),
        },
        blend: Vec3::ZERO,
        proxy: None,
        radiance: crate::SpecularProbeRadiance {
            face_size,
            texels: crate::SpecularProbeTexels::Rgba16Float(
                [half, half, half, test_support::to_half(1.)].repeat(texels),
            ),
        },
    }
}

/// The centre texel of `renderer`'s last frame's composite colour (rgb)
/// and the sky visibility recorded for that pixel.
fn centre(gpu: Gpu, renderer: &TestRenderer) -> [f32; 4] {
    let (device, queue) = gpu;
    let targets = renderer.targets();
    let pixel = ((SIZE[1] / 2) * SIZE[0] + SIZE[0] / 2) as usize;
    let at = pixel * 8;
    let composite = test_support::read(device, queue, targets.composite.texture(), 8);
    let rgb: [f32; 3] =
        std::array::from_fn(|channel| test_support::half(&composite[at + channel * 2..]));
    // A pixel that left its light to source completion (a negative lit
    // colour alpha) holds its sky visibility in the kept light's alpha.
    let color = test_support::read(device, queue, targets.color.texture(), 8);
    let split_bits = u16::from_le_bytes([color[at + 6], color[at + 7]]);
    let visibility = match renderer.dynamic_gi_light() {
        Some(light) if test_support::half(&color[at + 6..]) < 0. => {
            let light = test_support::read(device, queue, light.texture(), 16);
            f32::from_le_bytes(light[pixel * 16 + 12..pixel * 16 + 16].try_into().unwrap())
        }
        _ => crate::shading::gbuffer::decode_sky_visibility(split_bits),
    };
    [rgb[0], rgb[1], rgb[2], visibility]
}

// Plausible defects: the dynamic GI volume's sky visibility never reaches
// completion (the ambient target's alpha, or its deferred light's), so
// completion reflects the sky in full inside
// a closed room; or it occludes a probe's specular too. The oracle is
// Lagarde's occlusion at visibility 0, which is 0 for any lobe: a glossy
// black wall in a closed, unlit room under a bright sky, whose probes see
// no sky, reflects nothing once they have blended, where without the volume
// it reflects the sky; with a specular probe about it, it reflects the
// probe as without the volume. Its black base and the unlit room leave its
// light its environment specular alone.
#[test]
fn completion_occludes_the_skys_specular_by_the_visibility_the_dynamic_gi_volume_records() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let quality = |dynamic_gi| Settings {
        dynamic_gi,
        ..settings()
    };
    // One renderer for each quality, each frame a scene of its own.
    let mut without = TestRenderer::for_test(&device, &queue, SIZE, &settings());
    let mut with = TestRenderer::for_test(&device, &queue, SIZE, &quality(DynamicGiQuality::High));
    let mut frame = |dynamic_gi: DynamicGiQuality, probes: bool| -> [f32; 4] {
        let settings = quality(dynamic_gi);
        let renderer = if dynamic_gi == DynamicGiQuality::Off {
            &mut without
        } else {
            &mut with
        };
        let mut scene = Scene::new(&device, &queue);
        let environment = uniform_environment(gpu, &mut scene, 4.);
        // A closed grey room ten metres across about the camera, and a
        // wall within it facing the camera, its face at z = -2.
        let mut room = test_support::cube();
        room.materials[0].base = [0.5, 0.5, 0.5, 1.];
        room.materials[0].metallic = 0.;
        let mut wall = test_support::cube();
        let material = &mut wall.materials[0];
        material.base = [0., 0., 0., 1.];
        material.metallic = 0.;
        material.roughness = 0.1;
        for (asset, pose) in [
            (room, Mat4::from_scale(Vec3::splat(10.))),
            (
                wall,
                Mat4::from_translation(Vec3::new(0., 0., -2.3))
                    * Mat4::from_scale(Vec3::new(4., 4., 0.6)),
            ),
        ] {
            let ids = scene.add_asset(&device, &queue, asset).unwrap();
            scene
                .add_instance(
                    &device,
                    &queue,
                    InstanceState {
                        model: ids.model,
                        pose,
                        visible: true,
                        capture_visible: true,
                    },
                    Mobility::Static,
                )
                .unwrap();
        }
        if probes {
            scene
                .set_baked_specular_probes(&device, &queue, &[probe(8.)])
                .unwrap();
        }
        // Probes at -3, -1, 1 and 3 on each axis, all within the room.
        scene
            .set_dynamic_gi_volumes(
                &device,
                &[DynamicGiVolume {
                    origin: Vec3::splat(-3.),
                    spacing: Vec3::splat(2.),
                    probes: [4, 4, 4],
                }],
            )
            .unwrap();
        // No diffuse environment, so the frame's ambient adds nothing where
        // the volume does not light the wall.
        let mut input = input();
        input.environment = crate::FrameEnvironment::Map(environment);
        input.diffuse_environment.intensity = 0.;
        let output = crate::view::targets::target(&device, "frame", SIZE, gbuffer::COLOR);
        for _ in 0..4 {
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
        }
        centre(gpu, renderer)
    };
    let open = frame(DynamicGiQuality::Off, false);
    assert!(open[0] > 0.05 && open[3] == 1., "{open:?}");
    let dark = frame(DynamicGiQuality::High, false);
    assert!(
        dark[0..3].iter().all(|&c| c.abs() < 1e-3) && dark[3] < 1e-3,
        "{dark:?}"
    );
    let probe = frame(DynamicGiQuality::Off, true);
    assert!(probe[0] > open[0], "{probe:?}");
    let probe_dark = frame(DynamicGiQuality::High, true);
    for channel in 0..3 {
        assert!(
            (probe_dark[channel] - probe[channel]).abs() <= probe[channel] * 1e-3,
            "the probe's specular was occluded: {probe_dark:?}, {probe:?}"
        );
    }
}

// An unshadowed sun would light a sealed cave if either shading path
// skipped the grid. Light just the air in front of the wall, then move
// the same model into open air. Read linear HDR before tone mapping.
#[test]
fn light_grid_blocks_sun_and_relights_static_and_moving_receivers() {
    use crate::{LightCell, LightGrid, PreparedLightRegion};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut input = input();
    let output = crate::view::targets::target(&device, "frame", SIZE, gbuffer::COLOR);
    for (mobility, quality) in [
        (Mobility::Moving, DynamicGiQuality::Off),
        (Mobility::Static, DynamicGiQuality::High),
        (Mobility::Static, DynamicGiQuality::Ultra),
    ] {
        let mut settings = Settings {
            dynamic_gi: quality,
            ..settings()
        };
        // Exercise the fused lighting variant with a contact mask and
        // world-space reflections. Its Metal compiler failed on Apple GPUs.
        let combined = quality == DynamicGiQuality::Ultra;
        if combined {
            settings.contact_shadows = settings::ContactShadows::Medium;
            settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
            settings.world_space_reflections = settings::WorldSpaceReflections::Moving;
        }
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::NEG_Z,
            illuminance: 4.,
            shadow: combined.then_some(crate::DirectionalShadow::DEFAULT),
            ..Default::default()
        });
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let mut scene = Scene::new(&device, &queue);
        let mut wall = test_support::cube();
        wall.materials[0].base = [0.8, 0.8, 0.8, 1.];
        wall.materials[0].metallic = 0.;
        let model = scene.add_asset(&device, &queue, wall).unwrap().model;
        let state = |z| InstanceState {
            model,
            pose: Mat4::from_translation(Vec3::Z * z) * Mat4::from_scale(Vec3::new(4., 4., 1.)),
            visible: true,
            capture_visible: true,
        };
        let id = scene
            .add_instance(&device, &queue, state(-2.5), mobility)
            .unwrap();
        if quality != DynamicGiQuality::Off {
            // Keep the receiver outside probe coverage to isolate the
            // fallback supplied by deferred source completion.
            scene
                .set_dynamic_gi_volumes(
                    &device,
                    &[DynamicGiVolume {
                        origin: Vec3::splat(20.),
                        spacing: Vec3::ONE,
                        probes: [2; 3],
                    }],
                )
                .unwrap();
        }
        let mut draw = |scene: &mut Scene| {
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                scene,
                &input,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(scene);
            centre(gpu, &renderer)
        };
        let open = draw(&mut scene);
        let corner = Vec3::new(-1., -1., -2.);
        scene
            .set_light_grid(
                &device,
                &queue,
                Some(LightGrid {
                    origin: corner,
                    cell_size: Vec3::ONE,
                    cells: [2, 2, 2],
                    step: 0.,
                }),
            )
            .unwrap();
        let fill = |scene: &mut Scene, irradiance| {
            let cell = LightCell {
                irradiance,
                sky_visibility: 0.,
            };
            let region = PreparedLightRegion::new(corner, [2, 2, 1], &[cell; 4]).unwrap();
            scene.write_light_cells(&queue, &region).unwrap();
        };
        fill(&mut scene, [0.; 3]);
        let dark = draw(&mut scene);
        fill(&mut scene, [1., 0., 0.]);
        let lit = draw(&mut scene);
        assert!(
            open[1] > 0.1 && dark[0] < 0.001 && dark[3] < 0.001 && lit[0] > 0.1 && lit[1] < 0.001,
            "{mobility:?}: {open:?} {dark:?} {lit:?}"
        );
        if mobility == Mobility::Moving {
            scene.set_instance(&queue, id, state(-1.5)).unwrap();
            let moved = draw(&mut scene);
            assert!(moved[1] > 0.1 && moved[3] > 0.99, "{moved:?}");
        }
    }
}
