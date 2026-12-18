//! A displaced wedge behind the eye. Compare every HDR receiver with a
//! separately installed ordinary mesh, including both sides of the moving
//! edge. No programmable hit shading or skinned geometry in this fixture.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::View,
    image::Image,
    rig::{self, Gpu, Rig},
};
use sgl_3d::{
    AlphaMode, DirectionalLight, DirectionalShadow, InstanceId, InstanceState, Mobility, ModelMesh,
    PreparedModel, RayDisplacement,
    asset::{Material, Vertex},
    diagnostics::{BuildStep, DiagnosticTarget, counters},
    glam::{Mat4, Vec3},
    settings::{Antialiasing, ScreenSpaceReflections, WorldSpaceReflections},
};
use std::sync::Arc;

const LENS: View = View {
    size: [96, 96],
    fov_y: 1.,
    near: 0.1,
};

fn install(
    rig: &mut Rig,
    points: &[[f32; 3]],
    indices: Vec<u32>,
    material: Material,
    displaced: bool,
) -> InstanceId {
    install_mesh(rig, points, indices, material, displaced).0
}

fn install_mesh(
    rig: &mut Rig,
    points: &[[f32; 3]],
    indices: Vec<u32>,
    material: Material,
    displaced: bool,
) -> (InstanceId, sgl_3d::MaterialId) {
    let Gpu { device, queue } = &rig.gpu;
    let material = rig
        .scene
        .add_materials(device, queue, &[material], &[])
        .unwrap()[0];
    let vertices = points
        .iter()
        .map(|&position| Vertex {
            position,
            normal: [0., 0., 1.],
            tangent: [1., 0., 0., 1.],
            color: [1.; 4],
            uv: [0.; 2],
            uv1: [0.; 2],
        })
        .collect();
    let model = PreparedModel::new(vec![ModelMesh {
        material,
        vertices,
        indices,
        deformation: Default::default(),
    }])
    .unwrap();
    let model = if displaced {
        model.with_ray_displacement().unwrap()
    } else {
        model
    };
    let model = rig.scene.add_model(device, queue, model).unwrap();
    let id = rig
        .scene
        .add_instance(device, queue, InstanceState::new(model), Mobility::Static)
        .unwrap();
    (id, material)
}

// Parallel strips at z=+2, raised by 4.5 + x/8 metres. More than four
// triangles exercise the interior nodes as well as the inline leaves.
fn wedge(raised: bool, strips: u32) -> Arc<[[f32; 3]]> {
    (0..=strips)
        .flat_map(|i| {
            let x = i as f32 * 8. / strips as f32 - 4.;
            let low = if raised { 0.5 + x / 8. } else { -4. };
            [[x, low, 2.], [x, low + 3.25, 2.]]
        })
        .collect()
}

fn fixture(
    gpu: &Gpu,
    hardware: bool,
    shadow: bool,
    raised: bool,
    strips: u32,
) -> (Rig, InstanceId) {
    let (rig, id, _) = surface_fixture(gpu, hardware, shadow, raised, strips);
    (rig, id)
}

fn surface_fixture(
    gpu: &Gpu,
    hardware: bool,
    shadow: bool,
    raised: bool,
    strips: u32,
) -> (Rig, InstanceId, sgl_3d::MaterialId) {
    let mut rig = Rig::new(gpu, LENS, Antialiasing::Off, 0.);
    let view = &mut rig.views[0];
    view.settings.hardware_ray_tracing = hardware;
    view.settings.ray_traced_shadows = shadow;
    if shadow {
        view.input.directional_lights[0] = Some(DirectionalLight {
            direction: -Vec3::Z,
            angular_diameter: 0.,
            color: [1.; 3],
            illuminance: 6.,
            shadow: Some(DirectionalShadow::DEFAULT),
            ..Default::default()
        });
    } else {
        view.settings.screen_space_reflections = ScreenSpaceReflections::Full;
        view.settings.world_space_reflections = WorldSpaceReflections::All;
    }
    install(
        &mut rig,
        &[
            [-8., -8., -4.],
            [8., -8., -4.],
            [8., 8., -4.],
            [-8., 8., -4.],
        ],
        vec![0, 1, 2, 0, 2, 3],
        Material {
            base: [1.; 4],
            metallic: if shadow { 0. } else { 1. },
            roughness: 0.045,
            ..Default::default()
        },
        false,
    );
    let indices = (0..strips)
        .flat_map(|i| [0, 2, 3, 0, 3, 1].map(|v| v + 2 * i))
        .collect();
    let (id, material) = install_mesh(
        &mut rig,
        &wedge(raised, strips),
        indices,
        Material {
            visibility_group: 2,
            unlit: true,
            base: [6., 6., 6., 1.],
            double_sided: true,
            casts_directional_shadow: true,
            alpha: if shadow {
                AlphaMode::Opaque
            } else {
                AlphaMode::Mask { cutoff: 0.5 }
            },
            ..Default::default()
        },
        !raised,
    );
    (rig, id, material)
}

fn frame(rig: &mut Rig) -> Image {
    rig.views[0].input.camera_cut = true;
    rig.render(0);
    rig.read(DiagnosticTarget::Composite)
}

fn same(a: &Image, b: &Image) {
    let error = a
        .texels
        .iter()
        .zip(&b.texels)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0f32, f32::max);
    eprintln!("max HDR error {error}");
    assert_eq!(error, 0.);
}

fn compare(gpu: Gpu, hardware: bool, shadow: bool, strips: u32) {
    let (mut expected, _) = fixture(&gpu, hardware, shadow, true, strips);
    let raised = frame(&mut expected);
    let (mut rig, id) = fixture(&gpu, hardware, shadow, false, strips);
    let rest = frame(&mut rig);
    if hardware {
        assert!(
            rig.renderer
                .ray_tracing_in_effect(&rig.views[0].settings, &rig.scene)
        );
    }
    let original = rig.scene.diagnostic_resources();
    let positions = wedge(true, strips);
    rig.scene
        .set_instance_ray_positions(id, Some(positions.clone()))
        .unwrap();
    rig.render_unsubmitted(0);
    let actual = frame(&mut rig);
    same(&actual, &raised);
    // A 1-radian lens on a 96-pixel image puts these two rays at
    // y = +/-2.8 on the reflected panel or +/-1.12 on a shadow ray.
    let sign = if shadow { -1. } else { 1. };
    let change = |y| sign * (actual.value([48, y]) - rest.value([48, y]));
    assert!(
        change(23) > 0.25 && change(72) < -0.25,
        "upper {}, lower {}",
        change(23),
        change(72)
    );
    let before = counters();
    rig.scene
        .set_instance_ray_positions(id, Some(positions))
        .unwrap();
    rig.render(1);
    let delta = counters().since(&before);
    assert_eq!(
        delta.step(BuildStep::RayBvh).calls + delta.deformed_blas_builds,
        0
    );
    // Submit a different surface but abandon finish_frame. A return to the
    // committed shape still needs to undo that submitted BLAS build.
    rig.scene
        .set_instance_ray_positions(id, Some(wedge(false, strips)))
        .unwrap();
    rig.render_unfinished(2);
    rig.scene
        .set_instance_ray_positions(id, Some(wedge(true, strips)))
        .unwrap();
    same(&frame(&mut rig), &raised);
    rig.move_origin(Vec3::new(32., 16., -8.));
    expected.move_origin(Vec3::new(32., 16., -8.));
    same(&frame(&mut rig), &frame(&mut expected));
    rig.views[0].input.visibility_mask = 0;
    let absent = frame(&mut rig);
    assert!((absent.value([48, 23]) - rest.value([48, 23])).abs() < 0.02);
    rig.views[0].input.visibility_mask = !0;
    same(&frame(&mut rig), &frame(&mut expected));
    rig.scene.set_instance_ray_positions(id, None).unwrap();
    rig.move_origin(Vec3::new(-32., -16., 8.));
    same(&frame(&mut rig), &rest);
    assert_eq!(
        rig.scene.diagnostic_resources().ray_source_live,
        original.ray_source_live
    );
}

#[test]
fn basic_portable_mirror() {
    if let Some(gpu) = rig::floor_gpu() {
        compare(gpu, false, false, 8)
    }
}

#[test]
fn extended_portable_mirror() {
    if let Some(gpu) = rig::gpu() {
        compare(gpu, false, false, 128)
    }
}

fn hardware() -> Option<Gpu> {
    let gpu = rig::ray_gpu()?;
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("no hardware ray queries");
        return None;
    }
    Some(gpu)
}

#[test]
fn hardware_mirror() {
    if let Some(gpu) = hardware() {
        compare(gpu, true, false, 128)
    }
}

#[test]
fn displaced_shadow_blocks_the_sun() {
    if let Some(gpu) = hardware() {
        compare(gpu, true, true, 8)
    }
}

#[test]
fn reach_follows_the_tracing_view_and_reactivation_uses_the_latest_positions() {
    let Some(gpu) = rig::gpu() else { return };
    let (mut rig, id) = fixture(&gpu, false, false, false, 8);
    let (mut reference, _) = fixture(&gpu, false, false, true, 8);
    let active = rig.views[0].settings;
    rig.views[0].settings.world_space_reflections = WorldSpaceReflections::Off;
    rig.scene
        .set_instance_ray_positions(id, Some(wedge(false, 8)))
        .unwrap();
    let before = rig.scene.diagnostic_resources();
    rig.render(0);
    assert_eq!(
        rig.scene.diagnostic_resources().ray_source_live,
        before.ray_source_live
    );
    let second = rig.add_view(LENS, Antialiasing::Off);
    rig.views[second].settings = active;
    rig.look_view(
        second,
        scenario::geometry::Pose::at(Vec3::new(0., 0., -2000.)),
    );
    rig.render(1);
    assert_eq!(
        rig.scene.ray_displacement(id).unwrap(),
        RayDisplacement::Inactive
    );
    rig.look_view(second, scenario::geometry::Pose::at(Vec3::ZERO));
    rig.scene
        .set_instance_ray_positions(id, Some(wedge(true, 8)))
        .unwrap();
    rig.views[second].input.camera_cut = true;
    rig.render(2);
    same(
        &rig.read_view(second, DiagnosticTarget::Composite),
        &frame(&mut reference),
    );
    rig.render_order(3, &[0]);
    assert_eq!(
        rig.scene.diagnostic_resources().ray_source_live,
        before.ray_source_live
    );
}

#[test]
fn shadow_only_views_require_a_light_in_reach() {
    let Some(gpu) = hardware() else { return };
    let (mut rig, id) = fixture(&gpu, true, true, false, 8);
    rig.views[0].input.directional_lights[0] = None;
    let rest = rig.scene.diagnostic_resources();
    rig.scene
        .set_instance_ray_positions(id, Some(wedge(true, 8)))
        .unwrap();
    rig.render(0);
    assert_eq!(
        rig.scene.diagnostic_resources().ray_source_live,
        rest.ray_source_live
    );
    let light = sgl_3d::Light {
        position: Vec3::new(0., 0., -4.),
        range: 2.,
        casts_shadow: true,
        ..Default::default()
    };
    let lamp = rig.scene.add_light(&gpu.device, &gpu.queue, light).unwrap();
    rig.render(1);
    assert_eq!(
        rig.scene.diagnostic_resources().ray_source_live,
        rest.ray_source_live
    );
    rig.scene
        .set_light(&gpu.queue, lamp, sgl_3d::Light { range: 8., ..light })
        .unwrap();
    let before = counters();
    rig.render(2);
    assert_eq!(counters().since(&before).deformed_blas_builds, 1);
    let active = rig.scene.diagnostic_resources();
    // Observe wgpu-core's raw resource destructor, after work has retired.
    // The pinned HubReport omits acceleration structures. Releasing the
    // public handle alone cannot trigger this while a TLAS owns the BLAS.
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    log::set_logger(&Retirements).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    rig.views[0].settings.ray_traced_shadows = false;
    rig.render(3);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    log::set_max_level(log::LevelFilter::Off);
    assert_eq!(DROPPED.get(), 1);
    let disabled = rig.scene.diagnostic_resources();
    assert_eq!(disabled.ray_source_live, rest.ray_source_live);
    assert_eq!(disabled.blases + 1, active.blases);
}

thread_local! { static DROPPED: std::cell::Cell<usize> = const {std::cell::Cell::new(0)}; }
struct Retirements;
impl log::Log for Retirements {
    fn enabled(&self, meta: &log::Metadata<'_>) -> bool {
        meta.target() == "wgpu_core::resource"
    }
    fn log(&self, event: &log::Record<'_>) {
        if self.enabled(event.metadata()) {
            let message = event.args().to_string();
            if message.starts_with("Destroy raw") && message.contains("displaced ray BLAS") {
                DROPPED.set(DROPPED.get() + 1);
            }
        }
    }
    fn flush(&self) {}
}

// A receiver one metre behind the source sees the sampled disc through
// x=2.5 at z=-3.25 when the disc sample is x=10/3, outside both the
// attenuation sphere and the unscaled disc.
#[test]
fn soft_local_shadow_reaches_beyond_attenuation() {
    let Some(gpu) = hardware() else { return };
    let mut rig = Rig::new(&gpu, LENS, Antialiasing::Off, 0.);
    rig.views[0].settings.hardware_ray_tracing = true;
    rig.views[0].settings.ray_traced_shadows = true;
    install(
        &mut rig,
        &[
            [-3., -3., -4.],
            [3., -3., -4.],
            [3., 3., -4.],
            [-3., 3., -4.],
        ],
        vec![0, 1, 2, 0, 2, 3],
        Material::default(),
        false,
    );
    let rest = [[5., -1., -3.25], [6., -1., -3.25], [5., 1., -3.25]];
    let blocker = install(
        &mut rig,
        &rest,
        vec![0, 1, 2],
        Material {
            double_sided: true,
            ..Default::default()
        },
        true,
    );
    rig.scene
        .set_instance_ray_positions(blocker, Some(rest.map(|[x, y, z]| [x - 2.6, y, z]).into()))
        .unwrap();
    let mut light = sgl_3d::Light {
        position: Vec3::new(0., 0., -3.),
        range: 2.,
        casts_shadow: true,
        ..Default::default()
    };
    let lamp = rig.scene.add_light(&gpu.device, &gpu.queue, light).unwrap();
    for shape in [
        sgl_3d::LightShape::Point { radius: 1. },
        sgl_3d::LightShape::Spot {
            direction: -Vec3::Z,
            inner_angle: 0.25,
            outer_angle: 0.5,
            radius: 1.,
        },
    ] {
        light.shape = shape;
        rig.scene.set_light(&gpu.queue, lamp, light).unwrap();
        for (i, softness) in [1., 4.].into_iter().enumerate() {
            rig.views[0].input.shadow_softness = softness;
            rig.render(i as u32);
            assert_eq!(
                rig.scene.ray_displacement(blocker).unwrap(),
                [RayDisplacement::Inactive, RayDisplacement::Active][i]
            );
        }
    }
}

#[test]
fn blended_receivers_keep_hardware_reflection_reach_finite() {
    let Some(gpu) = hardware() else { return };
    let (mut rig, id) = fixture(&gpu, true, false, false, 8);
    let pane = install(
        &mut rig,
        &[[-1., -1., -2.], [1., -1., -2.], [0., 1., -2.]],
        vec![0, 1, 2],
        Material {
            alpha: AlphaMode::Blend {
                receives_screen_space_reflections: true,
                keeps_specular: true,
            },
            base: [1., 1., 1., 0.5],
            ..Default::default()
        },
        false,
    );
    let mut state = *rig.scene.instance(id).unwrap();
    state.pose = Mat4::from_translation(Vec3::Z * 2000.);
    rig.scene.set_instance(&gpu.queue, id, state).unwrap();
    rig.scene
        .set_instance_ray_positions(id, Some(wedge(true, 8)))
        .unwrap();
    let before = counters();
    rig.render(0);
    assert_eq!(
        rig.scene.ray_displacement(id).unwrap(),
        RayDisplacement::Inactive
    );
    let cost = counters().since(&before);
    assert_eq!(
        cost.deformed_blas_builds + cost.step(BuildStep::RayBvh).calls,
        0
    );
    let mut state = *rig.scene.instance(pane).unwrap();
    state.visible = false;
    rig.scene.set_instance(&gpu.queue, pane, state).unwrap();
    rig.render(1);
    assert_eq!(
        rig.scene.ray_displacement(id).unwrap(),
        RayDisplacement::Active
    );
}

#[path = "scenario_displaced_rays/grazing.rs"]
mod grazing;

fn animate_material(gpu: Gpu, hardware: bool, shadow: bool) {
    let (mut rig, id, m) = surface_fixture(&gpu, hardware, shadow, false, 8);
    let (mut reference, _) = fixture(&gpu, hardware, shadow, true, 8);
    reference.views[0].input.camera_cut = true;
    reference.render(60);
    let raised = reference.read(DiagnosticTarget::Composite);
    let rest = frame(&mut rig);
    let shader = rig
        .scene
        .add_shader(sgl_3d::ShaderSource {
            label: "moving wedge".into(),
            wgsl:
                "struct ShaderParams { lift:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.y+=min(c.time,1.)*(p.lift.x+c.instance.x*v.position.x);
 return out;
}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}"
                    .into(),
        })
        .unwrap();
    let mut material = rig.scene.material(m).unwrap();
    material.shader = Some(sgl_3d::MaterialShader {
        shader,
        displacement_bound: 5.,
    });
    rig.scene.set_material(&gpu.queue, m, material).unwrap();
    rig.scene
        .set_shader_parameters(&gpu.queue, m, bytemuck::bytes_of(&[4.5f32, 0., 0., 0.]))
        .unwrap();
    rig.scene
        .set_instance_shader_data(&gpu.queue, id, [0.125, 0., 0., 0.])
        .unwrap();
    rig.scene.use_material_ray_displacement(id).unwrap();
    same(&frame(&mut rig), &rest);
    let before = counters();
    rig.render_unsubmitted(60);
    rig.views[0].input.camera_cut = true;
    rig.render(60);
    let actual = rig.read(DiagnosticTarget::Composite);
    assert!((actual.value([48, 23]) - rest.value([48, 23])).abs() > 0.25);
    same(&actual, &raised);
    assert_eq!(counters().since(&before).step(BuildStep::RayBvh).calls, 0);
    if hardware {
        assert!(rig.renderer.ray_tracing_stats().hardware > 0);
    }
    same(&frame(&mut rig), &rest);
}

#[test]
fn gpu_displaced_portable_mirror() {
    if let Some(gpu) = rig::floor_gpu() {
        animate_material(gpu, false, false);
    }
}
#[test]
fn gpu_displaced_hardware_mirror() {
    if let Some(gpu) = hardware() {
        animate_material(gpu, true, false);
    }
}
#[test]
fn gpu_displaced_hardware_sun() {
    if let Some(gpu) = hardware() {
        animate_material(gpu, true, true);
    }
}
