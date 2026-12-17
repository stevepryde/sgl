//! Current textured media, before display mapping or temporal AA. Numerical
//! checks use the centre ray, plus full-frame comparisons for stale history.
//! Does not judge appearance or simulate fluid motion.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::Pose;
use scenario::rig::{Gpu, Rig, Shape, floor_gpu, gpu};
use scenario::temporal::VIEW;
use sgl_3d::diagnostics::DiagnosticTarget::Composite;
use sgl_3d::glam::{Vec2, Vec3};
use sgl_3d::settings::{Antialiasing, FogQuality, PlanarReflections};
use sgl_3d::{FogField, FogVolume, PlanarReflector, SceneError, ShaderResource, SurfaceMaterial};

const CENTRE: [u32; 2] = [96, 54];

fn texture(gpu: &Gpu, format: wgpu::TextureFormat) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fog slab"),
        size: wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        },
        format,
        dimension: wgpu::TextureDimension::D3,
        mip_level_count: 1,
        sample_count: 1,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

fn slab(gpu: &Gpu) -> (Rig, FogField, wgpu::Texture) {
    let mut rig = Rig::new(gpu, VIEW, Antialiasing::Off, 0.);
    let view = &mut rig.views[0];
    view.settings.atmosphere = true;
    view.settings.fog_filter = false;
    view.input.atmosphere = true;
    view.input.fog.length = 16.;
    let t = texture(gpu, wgpu::TextureFormat::Rgba8Unorm);
    gpu.queue.write_texture(
        t.as_image_copy(),
        &[255; 32],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(2),
        },
        t.size(),
    );
    let id = rig
        .scene
        .add_shader_resource(ShaderResource::Texture3d(t.clone()))
        .unwrap();
    let field = FogField {
        texture: id,
        volume: FogVolume {
            center: -Vec3::Z * 4.,
            size: Vec3::new(20., 20., 4.),
            density: 0.25,
            albedo: [0.; 3],
            edge_fade: 0.,
            ..Default::default()
        },
        emission: [0.25, 0., 0.],
    };
    (rig, field, t)
}

// The centre is within half a pixel of the axis. Allow for adjacent
// froxel rays, interpolation of the wall depth and half-float rounding.
fn near(actual: f32, expected: f32) {
    assert!((actual - expected).abs() < 0.003, "{actual} vs {expected}");
}

fn integral(gpu: &Gpu, quality: FogQuality) {
    let (mut rig, mut field, _) = slab(gpu);
    eprintln!("slab on {:?}, {quality:?}", rig.renderer.binding_tier());
    rig.views[0].settings.fog_quality = quality;
    for (frame, sigma) in [0., 0.25].into_iter().enumerate() {
        field.volume.density = sigma;
        rig.scene.update_fog_fields(&[field]).unwrap();
        rig.render(frame as u32);
        let rgb = rig.read(Composite).at(CENTRE);
        let expected = if sigma == 0. {
            0.25 * 4.
        } else {
            0.25 * (1. - (-sigma * 4.).exp()) / sigma
        };
        near(rgb[0], expected);
        near(rgb[1], 0.);
    }
    // A white wall halfway through the slab (at 4 m, midway between two
    // slice centres). Green sees only transmitted light, red also sees the
    // clipped source in front of the wall without amplifying the step.
    let wall = rig.add(
        &Shape::card(Vec2::splat(20.), 0., 1.),
        Pose::at(-4. * Vec3::Z),
        0,
    );
    rig.render(2);
    let rgb = rig.read(Composite).at(CENTRE);
    let slices = 64.0f32;
    let z0 = 16. * ((slices * 0.5 - 0.5) / slices).powi(2);
    let t0 = (-0.25f32 * (z0 - 2.)).exp();
    let t1 = (-0.25f32 * 2.).exp();
    let t = 0.5 * (t0 + t1);
    near(rgb[1], t);
    near(rgb[0] - rgb[1], 1. - t);
    // Between the same two slice centres as the wall, entirely behind it.
    // A guard slice or interpolating an unclipped step leaks red onto white.
    let mut thin = field;
    thin.volume.density = 0.;
    thin.volume.center.z = -4.055;
    thin.volume.size.z = 0.09;
    thin.emission = [1., 0., 0.];
    rig.scene.update_fog_fields(&[thin]).unwrap();
    for filter in [false, true] {
        rig.views[0].settings.fog_filter = filter;
        rig.render(3 + u32::from(filter));
        let rgb = rig.read(Composite).at(CENTRE);
        assert_eq!(rgb[0], rgb[1], "hidden emission {rgb:?}");
    }
    rig.views[0].settings.fog_filter = false;
    rig.set_visible(wall, false);
    rig.render(5);
    near(rig.read(Composite).at(CENTRE)[0], 0.09);
    // Move it across the wall within the same step. Only 3 cm is visible:
    // the wall samples halfway through the clipped step (0.015), and sky
    // sharing the same column must keep exact energy (0.03, never 0.06).
    rig.set_visible(wall, true);
    thin.volume.center.z = -4.015;
    rig.scene.update_fog_fields(&[thin]).unwrap();
    rig.render(6);
    let rgb = rig.read(Composite).at(CENTRE);
    near(rgb[0] - rgb[1], 0.015);
    // Put the wall's right edge through the centre column so wall and sky
    // share that column with the 3.96..3.99 m emitter in front of the wall.
    rig.place(wall, Pose::at(Vec3::new(-10., 0., -4.)));
    thin.volume.center.z = -3.975;
    thin.volume.size.z = 0.03;
    rig.scene.update_fog_fields(&[thin]).unwrap();
    rig.render(7);
    let image = rig.read(Composite);
    let wall_px = image.at([CENTRE[0] - 1, CENTRE[1]]);
    let sky_px = image.at([CENTRE[0] + 1, CENTRE[1]]);
    near(sky_px[0], 0.03);
    assert!(
        wall_px[0] - wall_px[1] <= 0.031,
        "wall over-emitted {wall_px:?}"
    );
    // An unobstructed emitter between the final slice centre and Fog::length
    // (15.8..15.9 m at 16 m reach) must still integrate its full 0.10.
    rig.set_visible(wall, false);
    thin.volume.center.z = -15.85;
    thin.volume.size.z = 0.10;
    rig.scene.update_fog_fields(&[thin]).unwrap();
    rig.render(8);
    near(rig.read(Composite).at(CENTRE)[0], 0.10);
    rig.scene.update_fog_fields(&[field]).unwrap();
    rig.set_visible(wall, true);
    rig.place(wall, Pose::at(-Vec3::Z));
    rig.render(9);
    near(rig.read(Composite).value(CENTRE), 1.);
    rig.set_visible(wall, false);
    rig.render(10);
    near(rig.read(Composite).at(CENTRE)[0], 1. - (-1f32).exp());
}

#[test]
fn basic_slab_and_occlusion() {
    if let Some(gpu) = floor_gpu() {
        integral(&gpu, FogQuality::Low);
    }
}

#[test]
fn adapter_slab_and_occlusion() {
    if let Some(gpu) = gpu() {
        integral(&gpu, FogQuality::High);
    }
}

// The two texel centres are at x = -1 and +1 m. Each ray stays
// between them, so the exact mean of the ramp is its midpoint value.
#[test]
fn a_local_radiance_ramp_integrates_along_oblique_rays() {
    let Some(gpu) = floor_gpu() else { return };
    let (mut rig, mut field, t) = slab(&gpu);
    field.volume.size.x = 4.;
    field.emission = [0.25; 3];
    gpu.queue.write_texture(
        t.as_image_copy(),
        &[255, 0, 0, 0, 0, 0, 255, 0].repeat(4),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(2),
        },
        t.size(),
    );
    rig.scene.update_fog_fields(&[field]).unwrap();
    rig.render(0);
    let image = rig.read(Composite);
    for x in [84, 96, 107] {
        let ray = VIEW.ray(&rig.views[0].input.camera, Vec2::new(x as f32 + 0.5, 54.5));
        let length = 4. / -ray.z;
        let midpoint = ray.x * length;
        let rgb = image.at([x, 54]);
        near(rgb[0], 0.25 * length * (1. - midpoint) * 0.5);
        near(rgb[2], 0.25 * length * (1. + midpoint) * 0.5);
    }
}

// A rotated slab has its short axis along local X. The density-only
// layer scatters isotropic 4π lux, and the fifth slot emits through that
// same extinction. Separate integrals would give the wrong red channel.
#[test]
fn rotated_overlapping_fields_scatter_and_emit_in_one_medium() {
    let Some(gpu) = floor_gpu() else { return };
    let (mut rig, mut field, _) = slab(&gpu);
    field.volume.rotation = sgl_3d::glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    field.volume.size = Vec3::new(4., 20., 20.);
    field.volume.albedo = [0., 1., 0.];
    field.emission = [0.; 3];
    let dark = FogField {
        volume: FogVolume {
            density: 0.,
            ..field.volume
        },
        ..field
    };
    let mut emitter = dark;
    emitter.emission = [0.25, 0., 0.];
    rig.scene
        .update_fog_fields(&[field, dark, dark, dark, emitter])
        .unwrap();
    rig.views[0].input.fog.anisotropy = 0.;
    rig.views[0].input.directional_lights[0] = Some(sgl_3d::DirectionalLight {
        illuminance: 4. * std::f32::consts::PI,
        ..Default::default()
    });
    rig.render(0);
    let rgb = rig.read(Composite).at(CENTRE);
    near(rgb[0], 1. - (-1f32).exp());
    near(rgb[1], 1. - (-1f32).exp());
    near(rgb[2], 0.);
}

#[test]
fn the_mirror_clips_the_return_path() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, mut field, _) = slab(&gpu);
    let plane = -4. * Vec3::Z;
    let reflector = rig
        .scene
        .add_planar_reflector(PlanarReflector::new(plane, Vec3::Z))
        .unwrap();
    let (_, id) = rig.add_emissive(Vec2::new(3.2, 1.8), [0.; 3], Pose::at(plane));
    rig.scene
        .set_material(
            &gpu.queue,
            id,
            SurfaceMaterial {
                base: [1.; 4],
                metallic: 1.,
                roughness: 0.,
                unlit: false,
                double_sided: false,
                planar_reflector: Some(reflector),
                ..rig.scene.material(id).unwrap()
            },
        )
        .unwrap();
    rig.views[0].settings.planar_reflections = PlanarReflections::Full;
    // The slab straddles the mirror. Only its front two metres contribute
    // in each direction. Calibrate the mirror response with a white card.
    rig.add_emissive(Vec2::splat(4.), [1.; 3], Pose::at(Vec3::Z * 2.));
    rig.render(0);
    let response = rig.read(Composite).at(CENTRE)[0];
    assert!(response > 0.8);
    field.volume.density = 0.;
    rig.scene.update_fog_fields(&[field]).unwrap();
    rig.render(1);
    let rgb = rig.read(Composite).at(CENTRE);
    // The mirror sits at 4 m (halfway between slice 31 at z0 and slice 32),
    // so the forward leg samples half a step conservatively while the return
    // leg in the reflected view sees the full two metres in front of the card.
    let z0 = 16. * (31.5f32 / 64.).powi(2);
    let forward = 0.5 * (0.25 * (z0 - 2.) + 0.5);
    near(rgb[0] - rgb[1], forward + 0.5 * response);
}

// An in-place write by a GPU producer, with no change of handle.
fn green(gpu: &Gpu, t: &wgpu::Texture) {
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                r#"
@group(0) @binding(0) var field:texture_storage_3d<rgba8unorm,write>;
@compute @workgroup_size(2,2,2) fn main(@builtin(global_invocation_id) p:vec3u){
 textureStore(field,p,vec4f(0.,1.,0.,0.));
}"#
                .into(),
            ),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&t.create_view(&Default::default())),
        }],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
}

#[test]
fn edits_motion_retry_and_retirement_match_a_fresh_view() {
    let Some(gpu) = gpu() else { return };
    let (mut rig, mut field, t) = slab(&gpu);
    rig.views[0].settings.fog_filter = true;
    rig.views[0].input.fog.density = 0.04;
    rig.views[0].input.backdrop = sgl_3d::Backdrop::Color([0.15; 3]);
    let fresh = rig.add_view(VIEW, Antialiasing::Off);
    let off = rig.add_view(VIEW, Antialiasing::Off);
    for i in [fresh, off] {
        rig.views[i].settings = rig.views[0].settings;
    }
    rig.views[off].settings.fog_fields = false;
    rig.render(0);
    let baseline = rig.read(Composite);
    field.volume.size.x = 1.;
    field.emission = [0.25; 3];
    rig.scene.update_fog_fields(&[field]).unwrap();
    rig.render(1);
    assert!(rig.read(Composite).value(CENTRE) > 0.5);
    green(&gpu, &t);
    rig.scene.shader_resource_written(field.texture).unwrap();
    for frame in 2..=6 {
        match frame {
            3 => {
                rig.render_unfinished(frame);
                field.volume.center.x = 1.8;
                rig.scene.update_fog_fields(&[field]).unwrap();
            }
            4 => rig.views[0].settings.fog_fields = false,
            5 => rig.views[0].settings.fog_fields = true,
            6 => rig.scene.update_fog_fields(&[]).unwrap(),
            _ => {}
        }
        rig.views[fresh].input.camera_cut = true;
        rig.views[fresh].settings = rig.views[0].settings;
        rig.render(frame);
        let current = rig.read(Composite);
        assert!(
            current == rig.read_view(fresh, Composite),
            "stale field on frame {frame}"
        );
        assert!(
            baseline == rig.read_view(off, Composite),
            "suspended view changed"
        );
        if frame == 2 {
            let rgb = current.at(CENTRE);
            near(rgb[0], baseline.at(CENTRE)[0]);
            assert!(rgb[1] > 0.8);
        } else {
            assert_eq!(current.at(CENTRE), baseline.at(CENTRE));
            assert_eq!(current == baseline, matches!(frame, 4 | 6));
        }
    }
    rig.scene.remove_shader_resource(field.texture).unwrap();
}

#[test]
fn invalid_replacements_preserve_the_live_resource() {
    let Some(gpu) = floor_gpu() else { return };
    let (mut rig, field, _) = slab(&gpu);
    let scene = &mut rig.scene;
    scene.update_fog_fields(&[field]).unwrap();
    let bad = scene
        .add_shader_resource(ShaderResource::Texture3d(texture(
            &gpu,
            wgpu::TextureFormat::R32Float,
        )))
        .unwrap();
    assert!(matches!(
        scene.update_fog_fields(&[FogField::new(bad)]),
        Err(SceneError::InvalidShaderResource(_))
    ));
    assert!(matches!(
        scene.update_fog_fields(&[field; 6]),
        Err(SceneError::DeviceLimit)
    ));
    assert!(matches!(
        scene.remove_shader_resource(field.texture),
        Err(SceneError::ShaderResourceInUse)
    ));
    scene.update_fog_fields(&[]).unwrap();
    scene.remove_shader_resource(field.texture).unwrap();
    assert!(matches!(
        scene.update_fog_fields(&[field]),
        Err(SceneError::UnknownShaderResource)
    ));
}
