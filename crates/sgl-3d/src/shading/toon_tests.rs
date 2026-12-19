//! D-251. Measure linear light before presentation or temporal filtering.
use crate::asset::Material;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{AmbientOcclusionQuality, Antialiasing, ScreenSpaceReflections, Settings};
use crate::{Camera, DirectionalLight, FrameInput, Scene, SceneError, ToonShading, test_support};
use glam::{Mat4, Vec3};

#[test]
fn invalid_uploads_and_replacements_leave_the_live_material_intact() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let id = scene
        .add_materials(&device, &queue, &[Material::default()], &[])
        .unwrap()[0];
    let original = scene.material(id).unwrap();
    for (unlit, toon) in [
        (true, ToonShading::default()),
        (
            false,
            ToonShading {
                shadow_tint: [0., f32::NAN, 0.],
                ..Default::default()
            },
        ),
        (
            false,
            ToonShading {
                rim_color: [1.01, 0., 0.],
                ..Default::default()
            },
        ),
        (
            false,
            ToonShading {
                softness: -0.01,
                ..Default::default()
            },
        ),
        (
            false,
            ToonShading {
                diffuse_ao_strength: f32::INFINITY,
                ..Default::default()
            },
        ),
    ] {
        let bad = Material {
            toon: Some(toon),
            unlit,
            ..Default::default()
        };
        assert!(matches!(
            scene.add_materials(&device, &queue, &[bad], &[]),
            Err(SceneError::InvalidMaterialFactors)
        ));
        let change = crate::SurfaceMaterial {
            toon: Some(toon),
            unlit,
            ..original
        };
        assert!(matches!(
            scene.set_material(&queue, id, change),
            Err(SceneError::InvalidMaterialFactors)
        ));
        assert_eq!(scene.material(id).unwrap(), original);
    }
}

// White Lambert without Fresnel under 10 pi lux. At half visibility
// the bright plateau survives, at quarter visibility it changes band.
// At N.V = 1/2 a red rim returns 1/32 of the remaining six units.
#[test]
fn plateaus_partial_shadows_soft_edges_and_sun_rim() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let cases: [[f32; 4]; 11] = [
        [0.25, 1., 1., 0.],
        [0.399, 1., 1., 0.],
        [0.4, 1., 1., 0.],
        [0.9, 1., 1., 0.],
        [1., 0.5, 1., 0.],
        [1., 0.25, 1., 0.],
        [0.4, 1., 1., 1.],
        [1., 1., 0.5, 0.],
        [1., 0., 0.001, 0.],
        [0.05, 1., 1., 0.],
        [1., 1., 0.001, 0.],
    ];
    let shader = super::lighting_model_tests::grid_wgsl()
        + r#"
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {
 let c=cases[id.x];
 var s=case_surface(vec3(sqrt(1.-c.z*c.z),0.,c.z),.5,vec3(1.),0.);
 s.dielectric_f0=vec3(0.);
 s.specular=0.;
 let light=LightSample(vec3(sqrt(1.-c.x*c.x),0.,c.x),vec3(31.41592654),c.y,0.,0.,NO_RECT_LIGHT,0.);
 let toon=ToonResponse(true,vec4(1.,.5,0.,c.w),vec4(1.,0.,0.,1.));
 let r=case_reflectance(s);
 result[id.x]=vec4(surface_visible_light(s,r,light,toon,true).radiance,surface_visible_light(s,r,light,toon,false).radiance.x);
}"#;
    let scene = Scene::new(&device, &queue);
    let rows = test_support::observe_surface(
        &device,
        &queue,
        &scene,
        bytemuck::cast_slice(&cases),
        &shader,
        cases.len() as u32,
        cases.len(),
    );
    let dark = [2., 1., 0., 2.];
    let bright = [4.; 4];
    for (row, expected) in rows.iter().zip([
        dark,
        dark,
        bright,
        bright,
        bright,
        dark,
        [3., 2.5, 2., 3.],
        [4.1875, 4., 4., 4.],
        [0.; 4],
        [0.5, 0.5, 0., 0.5],
        [9.97006, 4., 4., 4.],
    ]) {
        for (value, want) in row.iter().zip(expected) {
            assert!((value - want).abs() < 0.0001, "{row:?} vs {expected:?}");
        }
    }
}

#[test]
fn rectangles_keep_their_projected_area() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    for width in [2., 0.2, -2.] {
        scene
            .add_light(
                &device,
                &queue,
                crate::Light {
                    position: Vec3::Z,
                    shape: crate::LightShape::Rect {
                        direction: if width > 0. { Vec3::NEG_Z } else { Vec3::Z },
                        width_axis: Vec3::X,
                        width: f32::abs(width),
                        height: width.abs(),
                    },
                    intensity: 1.,
                    range: 10.,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let shader = super::lighting_model_tests::grid_wgsl()
        + r#"
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {
 var s=case_surface(vec3(0.,0.,1.),.5,vec3(1.),0.);
 s.dielectric_f0=vec3(0.);
 s.specular=0.;
 let light=LightSample(s.normal,vec3(1.),.5,0.,0.,id.x,0.);
 let toon=ToonResponse(true,vec4(0.),vec4(0.));
 result[id.x]=vec4(surface_visible_light(s,case_reflectance(s),light,toon,false).radiance,0.);
}"#;
    let rows = test_support::observe_surface(&device, &queue, &scene, &[0; 16], &shader, 3, 3);
    // Parallel, centred squares one metre away. Integrate cos²(theta)/(pi r²)
    // over the emitter with a midpoint rule independent of the LTC tables.
    for (row, width) in rows.iter().zip([2_f64, 0.2, 0.]) {
        let mut sum = 0.;
        let step = width / 128.;
        for i in 0..128 {
            for j in 0..128 {
                let x = (i as f64 - 63.5) * step;
                let y = (j as f64 - 63.5) * step;
                sum += step * step / (1. + x * x + y * y).powi(2);
            }
        }
        let expected = 0.4 * sum / std::f64::consts::PI;
        assert!(
            (row[0] as f64 - expected).abs() < 0.003 * expected + 1e-6,
            "{row:?} vs {expected}"
        );
    }
}

const SIZE: [u32; 2] = [32, 32];
fn settings() -> Settings {
    Settings {
        antialiasing: Antialiasing::Off,
        ambient_occlusion: AmbientOcclusionQuality::Off,
        screen_space_reflections: ScreenSpaceReflections::Off,
        atmosphere: false,
        ..Default::default()
    }
}
fn input() -> FrameInput {
    let mut input = FrameInput::new(Camera {
        eye: Vec3::Z * 2.,
        view: Mat4::from_translation(-Vec3::Z * 2.),
        projection: crate::perspective(0.7, 1., 0.1),
    });
    input.directional_lights[1] = Some(DirectionalLight::default());
    input
}
fn cube() -> crate::asset::Asset {
    let mut cube = test_support::cube();
    cube.materials[0] = Material {
        base: [1.; 4],
        metallic: 0.,
        specular: 0.,
        toon: Some(ToonShading::default()),
        ..Default::default()
    };
    cube
}
fn center(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView) -> f32 {
    test_support::read_view(device, queue, view, SIZE)[16 * 32 + 16][0]
}

#[test]
fn both_opaque_forms_and_captured_radiance_show_the_lit_band() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, cube());
    let settings = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let input = input();
    let mut frame = renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
    for fused in [false, true] {
        if fused && !renderer.test_fused_supported() {
            continue;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, fused);
        queue.submit([encoder.finish()]);
        let lit = center(&device, &queue, &renderer.targets().color);
        assert!((lit - 0.4).abs() < 0.001, "fused {fused}: {lit}");
    }
    scene.finish_open_frame();
    let capture = renderer
        .capture_specular_probe(
            &device,
            &queue,
            &mut scene,
            &input,
            &settings,
            input.camera.eye,
            64,
        )
        .unwrap();
    let crate::baked_specular_probe::SpecularProbeTexels::Rgba16Float(texels) = capture.texels
    else {
        unreachable!()
    };
    let peak = texels
        .chunks_exact(4)
        .map(|t| test_support::half(&t[0].to_le_bytes()))
        .fold(0., f32::max);
    assert!((peak - 0.4).abs() < 0.002, "probe {peak}");
}

#[test]
fn world_hits_read_edits_but_probe_transport_stays_physical() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let id = test_support::add_static(&device, &queue, &mut scene, cube())
        .0
        .materials[0];
    let settings = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut input = input();
    input.directional_lights[1].as_mut().unwrap().direction = Vec3::new(-0.96, 0., -0.28);
    let observation = r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {
 let o=vec3(0.,0.,2.);let d=vec3(0.,0.,-1.);
 let raw=scene_trace_nearest(SceneRay(vec4(o,0.),vec4(d,10.)),SCENE_SIDES_AS_RASTER);
 let hit=scene_decode_hit(raw,o,d);
 let visible=shade_ray_hit(hit,-d,SHADOW_RECEIVER_CAPTURE,vec3(0.),0.);
 let probe=shade_probe_hit_plan(hit,-d,vec3(0.),0.,1.);
 output[0]=vec4(visible,probe.direct_light.x);
}"#;
    let unchanged = (scene.edits, scene.materials.casters);
    for (toon, expected) in [
        (Some(ToonShading::default()), 0.14),
        (
            Some(ToonShading {
                shadow_tint: [1., 0., 0.],
                ..Default::default()
            }),
            0.2,
        ),
        (None, 0.28),
    ] {
        let mut values = scene.material(id).unwrap();
        values.toon = toon;
        scene.set_material(&queue, id, values).unwrap();
        assert_eq!((scene.edits, scene.materials.casters), unchanged);
        let row = test_support::observe_ray_hits(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            observation,
            1,
        )[0];
        assert!(
            (row[0] - expected).abs() < 0.001 && (row[3] - 0.28).abs() < 0.001,
            "visible vs transport {row:?} expected {expected}"
        );
    }
}

// With no scattering or specular reflection, unit white hemisphere fill
// leaves the open diffuse response alone in the ambient attachment.
// An opaque black ORM map removes the entire exempt share before completion.
#[test]
fn screen_ao_scales_only_the_exposed_diffuse_share() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut model = cube();
    model.images = vec![crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
        1,
        1,
        image::Rgba([0, 255, 0, 255]),
    ))];
    let m = &mut model.materials[0];
    m.mr_texture = Some(crate::asset::MaterialTexture::new(0));
    m.occlusion_texture = m.mr_texture;
    let id = test_support::add_static(&device, &queue, &mut scene, model)
        .0
        .materials[0];
    let settings = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut input = input();
    input.directional_lights = [None, None];
    input.hemisphere_light = crate::HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: std::f32::consts::PI,
    };
    for map in [0., 0.5, 1.] {
        for a in [0., 0.5, 1.] {
            let mut values = scene.material(id).unwrap();
            values.toon.as_mut().unwrap().diffuse_ao_strength = a;
            values.base = [1., 0.25, 0.25, 1.];
            values.occlusion_strength = map;
            scene.set_material(&queue, id, values).unwrap();
            let mut frame =
                renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, false);
            queue.submit([encoder.finish()]);
            let lit = center(&device, &queue, &renderer.targets().color);
            let exposed = center(&device, &queue, &renderer.targets().ambient);
            // At half visibility the packed scalar bounce passes about
            // 75.3% of the light. Only the exempt share sees it this early.
            let exempt = if map == 0. {
                1.
            } else if map == 1. {
                0.
            } else {
                0.753
            };
            let expected = a + (1. - a) * exempt;
            assert!(
                (lit - expected).abs() < 0.004 && (exposed - a).abs() < 0.01,
                "map {map} strength {a}: lit {lit} exposed {exposed}"
            );
            scene.finish_open_frame();
        }
    }
}
