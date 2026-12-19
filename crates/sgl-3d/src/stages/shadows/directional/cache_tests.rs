//! Behavioral and F-4 commit-safety tests for directional shadow cascade caching.
use crate::TestRenderer;
use crate::content::asset::Asset;
use crate::content::lighting::{DirectionalLight, DirectionalShadow};
use crate::content::material::AlphaMode;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::test_support;
use crate::view::CascadeWork;
use crate::{Camera, FrameInput, InstanceState, Mobility, Scene};
use glam::{Mat4, Vec3};

const SIZE: [u32; 2] = [64, 64];

fn settings() -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        ambient_occlusion: settings::AmbientOcclusionQuality::Off,
        screen_space_reflections: settings::ScreenSpaceReflections::Off,
        atmosphere: false,
        shadow_quality: settings::ShadowQuality::Low,
        ..Settings::default()
    }
}

fn input_with_sun(cascades: u32) -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: glam::camera::rh::view::look_at_mat4(Vec3::new(0., 6., 10.), Vec3::ZERO, Vec3::Y),
        projection: crate::perspective(1.0, 1.0, 0.1),
        eye: Vec3::new(0., 6., 10.),
    });
    input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(-0.2, -1.0, -0.3).normalize(),
        color: [1.0; 3],
        illuminance: 20.0,
        shadow: Some(DirectionalShadow {
            distance: 80.0,
            cascades,
        }),
        ..DirectionalLight::default()
    });
    input
}

fn add_box(
    gpu: (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    pose: Mat4,
    mobility: Mobility,
) -> crate::InstanceId {
    let asset: Asset = test_support::cube();
    let model = scene.add_asset(gpu.0, gpu.1, asset).unwrap().model;
    scene
        .add_instance(
            gpu.0,
            gpu.1,
            InstanceState {
                pose,
                ..InstanceState::new(model)
            },
            mobility,
        )
        .unwrap()
}

fn render_frame(
    gpu: (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    cfg: &Settings,
    output: &wgpu::TextureView,
    finish: bool,
) {
    let mut encoder = gpu.0.create_command_encoder(&Default::default());
    renderer.render(gpu.0, gpu.1, &mut encoder, scene, input, cfg, output, None);
    if finish {
        gpu.1.submit([encoder.finish()]);
        renderer.finish_frame(scene);
    } else {
        drop(encoder);
    }
}

/// Verifies stationary reuse, exact output parity, selective static invalidation
/// (including a caster beyond the omitted near plane), moving caster lifecycle,
/// origin-move invalidation (including away-and-back), and material/mask edits.
#[test]
fn directional_cascade_cache_reuses_and_invalidates_exactly() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let cfg = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &cfg);
    let output = crate::view::targets::target(&device, "output", SIZE, gbuffer::COLOR);
    let mut scene = Scene::new(&device, &queue);
    // Floor + static caster inside cascade 0.
    add_box(
        gpu,
        &mut scene,
        Mat4::from_translation(Vec3::new(0., -0.5, 0.)) * Mat4::from_scale(Vec3::new(40., 1., 40.)),
        Mobility::Static,
    );
    let caster_asset = test_support::cube();
    let caster_added = scene.add_asset(&device, &queue, caster_asset).unwrap();
    let caster_material = caster_added.materials[0];
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(0., 1.5, 0.)),
                ..InstanceState::new(caster_added.model)
            },
            Mobility::Static,
        )
        .unwrap();
    let input = input_with_sun(4);

    // Frame 0: draws all 4 cascades.
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    let draws0 = renderer.view.diagnostic_draws();
    assert!(draws0.cascades.iter().all(|&d| d > 0));
    let frame0_pixels = test_support::read(&device, &queue, output.texture(), 8);

    // Frame 1: stationary identical inputs -> reuses all 4 cascades, zero draws, bit-identical image.
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);
    let draws1 = renderer.view.diagnostic_draws();
    assert_eq!(draws1.cascades, vec![0, 0, 0, 0]);
    let frame1_pixels = test_support::read(&device, &queue, output.texture(), 8);
    assert_eq!(
        frame0_pixels, frame1_pixels,
        "cached cascade output must match freshly drawn output bit-for-bit"
    );

    // Static edit placed high toward the light (beyond the 20m pancake, omitted near plane!)
    // must still invalidate the cascades it projects onto.
    let to_light = -input.directional_lights[0].unwrap().direction;
    let high_caster = add_box(
        gpu,
        &mut scene,
        Mat4::from_translation(to_light * 60.0),
        Mobility::Static,
    );
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(
        renderer.view.views.cascade_work[0],
        CascadeWork::Draw,
        "caster beyond the omitted near plane must invalidate cascade 0"
    );
    // Next stationary frame reuses again.
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);
    scene.remove_instance(high_caster).unwrap();
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work[0], CascadeWork::Draw);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Moving caster: arrival -> Draw, steady presence -> Draw, departure -> Draw once -> Reuse!
    let mover = add_box(
        gpu,
        &mut scene,
        Mat4::from_translation(Vec3::new(0., 2.0, 0.)),
        Mobility::Moving,
    );
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work[0], CascadeWork::Draw);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work[0], CascadeWork::Draw);
    // Move far out of all cascades: must redraw once to erase shadow, then reuse.
    scene
        .set_instance(
            &queue,
            mover,
            InstanceState {
                pose: Mat4::from_translation(Vec3::new(500., 2.0, 500.)),
                ..*scene.instance(mover).unwrap()
            },
        )
        .unwrap();
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work[0], CascadeWork::Draw);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Render origin move away AND back to zero must still invalidate via origin_revision.
    scene
        .move_origin(&device, &queue, Vec3::new(5.0, 0.0, 0.0))
        .unwrap();
    scene
        .move_origin(&device, &queue, Vec3::new(-5.0, 0.0, 0.0))
        .unwrap();
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Material caster edit invalidates all layers.
    let mut mat = scene.material(caster_material).unwrap();
    mat.alpha = AlphaMode::Mask { cutoff: 0.25 };
    scene.set_material(&queue, caster_material, mat).unwrap();
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Visibility mask change invalidates all layers.
    let mut masked_input = input;
    masked_input.visibility_mask = 1;
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &masked_input,
        &cfg,
        &output,
        true,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &masked_input,
        &cfg,
        &output,
        true,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Anisotropic filtering change updates samplers and must invalidate cached layers.
    let aniso_off = Settings {
        anisotropic_filtering: settings::AnisotropicFiltering::Off,
        ..cfg
    };
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &masked_input,
        &aniso_off,
        &output,
        true,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &masked_input,
        &aniso_off,
        &output,
        true,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Overflowing (non-empty, nonfinite) static-edit bounds must conservatively invalidate.
    let mut overflow_asset = test_support::cube();
    let mut far_vertex = overflow_asset.meshes[0].vertices[0];
    far_vertex.position = [f32::MAX * 0.75, 0.0, 0.0];
    overflow_asset.meshes[0].vertices.push(far_vertex);
    let overflow_model = scene
        .add_asset(&device, &queue, overflow_asset)
        .unwrap()
        .model;
    let overflow_id = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_scale(Vec3::splat(2.0)),
                ..InstanceState::new(overflow_model)
            },
            Mobility::Static,
        )
        .unwrap();
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &masked_input,
        &aniso_off,
        &output,
        true,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    scene.remove_instance(overflow_id).unwrap();
}

/// Verifies F-4 commit safety for directional cascade caching: abandoned redraws
/// invalidate overwritten physical layers, abandoned disabled renders preserve
/// committed layers, finished disabled renders retire them, and planning passes
/// never corrupt committed cache state.
#[test]
fn directional_cascade_cache_honors_commit_and_planning_safety() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let cfg = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &cfg);
    let output = crate::view::targets::target(&device, "output", SIZE, gbuffer::COLOR);
    let mut scene = Scene::new(&device, &queue);
    add_box(
        gpu,
        &mut scene,
        Mat4::from_translation(Vec3::new(0., -0.5, 0.)) * Mat4::from_scale(Vec3::new(20., 1., 20.)),
        Mobility::Static,
    );
    let input = input_with_sun(4);
    let mut no_sun = input;
    no_sun.directional_lights[0] = None;

    // Warm committed cache.
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Real planning pass (even with a turned sun and different ShadowQuality)
    // must never corrupt or drop committed directional cache layers.
    let mut planned_sun = input;
    planned_sun.directional_lights[0]
        .as_mut()
        .unwrap()
        .direction = Vec3::new(0.5, -1.0, 0.1).normalize();
    let planned_high = Settings {
        shadow_quality: settings::ShadowQuality::High,
        ..cfg
    };
    let compilation = renderer.renderer.compile(
        &device,
        &queue,
        &mut scene,
        &mut [crate::ViewFrame {
            view: &mut renderer.view,
            input: &planned_sun,
            settings: &planned_high,
            output: crate::ViewOutput::Texture(&output),
            timing: None,
        }],
    );
    for job in compilation.jobs {
        job.run();
    }
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(
        renderer.view.views.cascade_work,
        [CascadeWork::Reuse; 4],
        "planning pass must preserve committed directional cascade cache"
    );

    // Abandoned disabled frame must preserve committed cache on retry.
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &no_sun,
        &cfg,
        &output,
        false,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Unused; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Finished disabled frame retires committed cache -> next enabled frame redraws.
    render_frame(gpu, &mut renderer, &mut scene, &no_sun, &cfg, &output, true);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Abandoned redraw (different sun angle) marks physical layers untrustworthy -> retry redraws.
    let mut turned = input;
    turned.directional_lights[0].as_mut().unwrap().direction =
        Vec3::new(0.4, -1.0, 0.2).normalize();
    render_frame(
        gpu,
        &mut renderer,
        &mut scene,
        &turned,
        &cfg,
        &output,
        false,
    );
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &cfg, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);

    // Shadow quality resize replaces texture and invalidates cache.
    let high = Settings {
        shadow_quality: settings::ShadowQuality::High,
        ..cfg
    };
    render_frame(gpu, &mut renderer, &mut scene, &input, &high, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Draw; 4]);
    render_frame(gpu, &mut renderer, &mut scene, &input, &high, &output, true);
    assert_eq!(renderer.view.views.cascade_work, [CascadeWork::Reuse; 4]);
}

/// Holding clock, geometry, and the shadow-casting light fixed while changing
/// an unshadowed primary light across a masked shader's coverage threshold
/// redraws cascades for a sun-reading masked caster and updates its shadow,
/// while preserving full cascade cache reuse for a non-reading masked caster.
#[test]
fn primary_sun_updates_masked_shadow_coverage() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let cfg = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &cfg);
    let output = crate::view::targets::target(&device, "output", SIZE, gbuffer::COLOR);

    let make_input = |primary_illuminance: f32| {
        let mut input = FrameInput::new(Camera {
            view: glam::camera::rh::view::look_at_mat4(Vec3::new(0., 6., 8.), Vec3::ZERO, Vec3::Y),
            projection: crate::perspective(1.0, 1.0, 0.1),
            eye: Vec3::new(0., 6., 8.),
        });
        // Slot 0: unshadowed primary light (selected for SurfaceContext::sun_color).
        input.directional_lights[0] = Some(DirectionalLight {
            direction: Vec3::new(0., -1., 0.),
            color: [1., 1., 1.],
            illuminance: primary_illuminance,
            shadow: None,
            ..DirectionalLight::default()
        });
        // Slot 1: fixed shadow-casting directional light whose cascades never move.
        input.directional_lights[1] = Some(DirectionalLight {
            direction: Vec3::new(0., -1., 0.),
            color: [1., 1., 1.],
            illuminance: 20.,
            shadow: Some(DirectionalShadow {
                distance: 40.,
                cascades: 2,
            }),
            ..DirectionalLight::default()
        });
        input
    };

    const SUN_MASK_SHADER: &str = r#"
struct ShaderParams { unused:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color.a=select(0.,1.,ctx.sun_color.r>1.5);
 return out;
}
"#;
    const STILL_MASK_SHADER: &str = r#"
struct ShaderParams { unused:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 return s;
}
"#;

    let build_scene = |wgsl: &str| {
        let mut scene = Scene::new(&device, &queue);
        // Floor receiving the shadow.
        add_box(
            gpu,
            &mut scene,
            Mat4::from_translation(Vec3::new(0., -0.5, 0.))
                * Mat4::from_scale(Vec3::new(40., 1., 40.)),
            Mobility::Static,
        );
        // Large horizontal masked blocker directly overhead at y = 2, outside camera center view.
        let mut blocker = test_support::cube();
        blocker.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
        let added = scene.add_asset(&device, &queue, blocker).unwrap();
        let shader = scene
            .add_shader(crate::ShaderSource {
                wgsl: wgsl.into(),
                label: "sun mask".into(),
            })
            .unwrap();
        test_support::set_shader(&mut scene, &queue, added.materials[0], (shader, 0.));
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::new(0., 2.5, 0.))
                        * Mat4::from_scale(Vec3::new(4., 0.1, 4.)),
                    visible: false,
                    capture_visible: true,
                    ..InstanceState::new(added.model)
                },
                Mobility::Static,
            )
            .unwrap();
        scene
    };

    let center_luma = || {
        let bytes = test_support::read(&device, &queue, output.texture(), 8);
        let base = ((32 * SIZE[0] + 32) * 8) as usize;
        test_support::half(&bytes[base..base + 2])
            + test_support::half(&bytes[base + 2..base + 4])
            + test_support::half(&bytes[base + 4..base + 6])
    };

    // Sun-reading masked caster: changing slot 0 across threshold redraws cascades and flips shadow.
    let mut reading_scene = build_scene(SUN_MASK_SHADER);
    let opaque_sun = make_input(2.0);
    let cutout_sun = make_input(1.0);
    render_frame(
        gpu,
        &mut renderer,
        &mut reading_scene,
        &opaque_sun,
        &cfg,
        &output,
        true,
    );
    assert_eq!(
        renderer.view.views.cascade_work[..2],
        [CascadeWork::Draw; 2]
    );
    let shadowed_luma = center_luma();
    // Unchanged primary sun -> reuses both cascades.
    render_frame(
        gpu,
        &mut renderer,
        &mut reading_scene,
        &opaque_sun,
        &cfg,
        &output,
        true,
    );
    assert_eq!(
        renderer.view.views.cascade_work[..2],
        [CascadeWork::Reuse; 2]
    );
    // Cross threshold -> cascade 1 (which the blocker at ~9 m reaches) redraws
    // while cascade 0 (0.1..4 m, untouched) stays reused, and the floor shadow lifts.
    render_frame(
        gpu,
        &mut renderer,
        &mut reading_scene,
        &cutout_sun,
        &cfg,
        &output,
        true,
    );
    assert_eq!(
        renderer.view.views.cascade_work[0],
        CascadeWork::Reuse,
        "cascade 0 untouched by the sun-reading blocker should stay reused"
    );
    assert_eq!(
        renderer.view.views.cascade_work[1],
        CascadeWork::Draw,
        "changing primary sun must redraw cascade 1 for sun-reading masked caster"
    );
    let lit_luma = center_luma();
    assert!(
        lit_luma > shadowed_luma * 2.0,
        "cut-out caster should lift floor shadow: lit {lit_luma} vs shadowed {shadowed_luma}"
    );
    render_frame(
        gpu,
        &mut renderer,
        &mut reading_scene,
        &cutout_sun,
        &cfg,
        &output,
        true,
    );
    assert_eq!(
        renderer.view.views.cascade_work[..2],
        [CascadeWork::Reuse; 2]
    );

    // Non-reading masked caster: changing slot 0 keeps full cascade cache reuse.
    let mut still_scene = build_scene(STILL_MASK_SHADER);
    render_frame(
        gpu,
        &mut renderer,
        &mut still_scene,
        &opaque_sun,
        &cfg,
        &output,
        true,
    );
    assert_eq!(
        renderer.view.views.cascade_work[..2],
        [CascadeWork::Draw; 2]
    );
    render_frame(
        gpu,
        &mut renderer,
        &mut still_scene,
        &cutout_sun,
        &cfg,
        &output,
        true,
    );
    assert_eq!(
        renderer.view.views.cascade_work[..2],
        [CascadeWork::Reuse; 2],
        "non-sun-reading masked caster must keep cascade cache reuse across primary sun changes"
    );
}

#[test]
fn scatter_cascade_fade_invalidates_stable_projection() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let cfg = settings();
    let mut renderer = TestRenderer::for_test(&d, &q, SIZE, &cfg);
    let output = crate::view::targets::target(&d, "output", SIZE, gbuffer::COLOR);
    let mut scene = Scene::new(&d, &q);
    let input = input_with_sun(1);
    let model = scene.add_asset(&d, &q, test_support::cube()).unwrap().model;
    let mut batch =
        crate::ScatterBatch::new(model, &[crate::ScatterInstance::new(Mat4::IDENTITY)]).unwrap();
    batch.casts_shadows = true;
    batch.distance_fade = Some(8.0..16.0);
    let id = scene.add_scatter(&d, &q, batch).unwrap();
    let mut frame = |scene: &mut Scene, input: &FrameInput, finish| {
        render_frame((&d, &q), &mut renderer, scene, input, &cfg, &output, finish);
        renderer.view.views.cascade_work[0]
    };
    assert_eq!(frame(&mut scene, &input, true), CascadeWork::Draw);
    assert_eq!(frame(&mut scene, &input, true), CascadeWork::Reuse);
    let mut moved = input;
    moved.camera.eye.z += 0.001;
    assert_eq!(frame(&mut scene, &moved, true), CascadeWork::Draw);
    scene.remove_scatter(id).unwrap();
    assert_eq!(frame(&mut scene, &moved, false), CascadeWork::Draw);
    assert_eq!(frame(&mut scene, &moved, true), CascadeWork::Draw);
    assert_eq!(frame(&mut scene, &moved, true), CascadeWork::Reuse);
}

#[test]
fn scatter_reused_cascade_releases_retired_shader_fields() {
    let Some((instance, d, q)) = test_support::counted_device() else {
        return;
    };
    let cfg = settings();
    let mut renderer = TestRenderer::for_test(&d, &q, SIZE, &cfg);
    let output = crate::view::targets::target(&d, "output", SIZE, gbuffer::COLOR);
    let mut scene = Scene::new(&d, &q);
    let ids = scene.add_asset(&d, &q, test_support::cube()).unwrap();
    let [old, new] = test_support::field_buffers(&d, &mut scene);
    // Fragment colour alone leaves the opaque caster's depth unchanged.
    let shader = scene
        .add_shader(
            crate::ShaderSource {
                label: "caster colour".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var o=s;
 o.base_color=shader_input_0(0u);
 return o;
}"#
                .into(),
            }
            .with_resources([old]),
        )
        .unwrap();
    test_support::set_shader(&mut scene, &q, ids.materials[0], (shader, 0.));
    let mut batch =
        crate::ScatterBatch::new(ids.model, &[crate::ScatterInstance::new(Mat4::IDENTITY)])
            .unwrap();
    batch.casts_shadows = true;
    scene.add_scatter(&d, &q, batch).unwrap();
    let input = input_with_sun(1);
    let mut frame = |scene: &mut Scene| {
        render_frame((&d, &q), &mut renderer, scene, &input, &cfg, &output, true);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        (
            renderer.view.views.cascade_work[0],
            instance
                .generate_report()
                .unwrap()
                .hub_report()
                .buffers
                .num_allocated,
        )
    };
    assert_eq!(frame(&mut scene).0, CascadeWork::Draw);
    scene.set_shader_resources(shader, &[new]).unwrap();
    frame(&mut scene);
    let (work, before) = frame(&mut scene);
    assert_eq!(work, CascadeWork::Reuse);
    scene.remove_shader_resource(old).unwrap();
    let (work, after) = frame(&mut scene);
    assert_eq!(work, CascadeWork::Reuse);
    assert_eq!(before - after, 1);
}
