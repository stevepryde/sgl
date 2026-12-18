//! The camera at zero looks down -Z. A mirror and a diffuse receiver
//! share the plane z=-2. Their only light is a panel BEHIND the camera.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::{
    geometry::View,
    image::Image,
    rig::{self, Gpu, Rig},
};
use sgl_3d::{
    DynamicGiVolume, HemisphereLight, InstanceState, MaterialId, Mobility, ShaderResource,
    ShaderResourceId,
    asset::{self, Asset, CpuMesh, Material, MaterialTexture, Vertex},
    diagnostics::DiagnosticTarget,
    glam::Vec3,
    settings::{Antialiasing, DynamicGiQuality, ScreenSpaceReflections, WorldSpaceReflections},
};

fn panel(
    rig: &mut Rig,
    x: [f32; 2],
    z: f32,
    repeat: f32,
    material: Material,
    image: Option<image::RgbaImage>,
) -> MaterialId {
    let vertices = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)].map(|(u, v)| Vertex {
        position: [x[0] + u * (x[1] - x[0]), (v - 0.5) * 6., z],
        uv: [u * repeat, v * repeat],
        uv1: [0.; 2],
        normal: [0., 0., 1.],
        color: [1.; 4],
        tangent: [1., 0., 0., 1.],
    });
    let asset = Asset {
        meshes: vec![CpuMesh {
            vertices: vertices.into(),
            indices: vec![0, 1, 2, 0, 2, 3],
            material: 0,
            deformation: Default::default(),
        }],
        materials: vec![material],
        images: image.into_iter().map(asset::Image::Rgba8).collect(),
        rig: Default::default(),
        ignored: vec![],
        lights: Default::default(),
        instanced: vec![],
    };
    let Gpu { device, queue } = &rig.gpu;
    let ids = rig.scene.add_asset(device, queue, asset).unwrap();
    rig.scene
        .add_instance(
            device,
            queue,
            InstanceState::new(ids.model),
            Mobility::Static,
        )
        .unwrap();
    ids.materials[0]
}

fn black() -> Material {
    Material {
        base: [0., 0., 0., 1.],
        specular: 0.,
        metallic: 0.,
        roughness: 1.,
        double_sided: true,
        ..Default::default()
    }
}

fn room(gpu: &Gpu, hardware: bool, roughness: f32, gi: bool) -> Rig {
    let mut r = Rig::new(
        gpu,
        View {
            size: [96, 64],
            fov_y: 0.8,
            near: 0.05,
        },
        Antialiasing::Off,
        0.,
    );
    let view = &mut r.views[0];
    view.input.hemisphere_light = HemisphereLight {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
    };
    view.settings.screen_space_reflections = ScreenSpaceReflections::Full;
    view.settings.world_space_reflections = WorldSpaceReflections::All;
    view.settings.hardware_ray_tracing = hardware;
    if gi {
        view.settings.dynamic_gi = DynamicGiQuality::High;
        view.settings.diagnostics.dynamic_gi = true;
        r.scene
            .set_dynamic_gi_volumes(
                &gpu.device,
                &[DynamicGiVolume {
                    origin: Vec3::new(-1.5, -1.5, -2.5),
                    spacing: Vec3::ONE,
                    probes: [4, 4, 3],
                }],
            )
            .unwrap();
    }
    panel(
        &mut r,
        [-3., 0.],
        -2.,
        1.,
        Material {
            base: [1.; 4],
            metallic: 1.,
            roughness,
            ..Default::default()
        },
        None,
    );
    panel(
        &mut r,
        [0., 3.],
        -2.,
        1.,
        Material {
            base: [0.5, 0.5, 0.5, 1.],
            ..black()
        },
        None,
    );
    r
}

fn field(
    r: &mut Rig,
    material: MaterialId,
    [width, height]: [u32; 2],
) -> (wgpu::Texture, ShaderResourceId) {
    let t = r.gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("game radiance"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        sample_count: 1,
        mip_level_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let id = r
        .scene
        .add_shader_resource(ShaderResource::Texture2d(t.clone()))
        .unwrap();
    r.scene
        .set_ray_emission(&r.gpu.queue, material, Some(id))
        .unwrap();
    assert!(matches!(
        r.scene.remove_shader_resource(id),
        Err(sgl_3d::SceneError::ShaderResourceInUse)
    ));
    (t, id)
}

fn write(
    r: &mut Rig,
    (t, id): &(wgpu::Texture, ShaderResourceId),
    pixel: impl Fn(u32) -> [f32; 4],
) {
    let row: Vec<_> = (0..t.width()).map(pixel).collect();
    r.gpu.queue.write_texture(
        t.as_image_copy(),
        bytemuck::cast_slice(&row.repeat(t.height() as usize)),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16 * t.width()),
            rows_per_image: None,
        },
        t.size(),
    );
    r.scene.shader_resource_written(*id).unwrap();
}

// Three regions inside the reflected stripes' projections and on the wall.
fn sample(image: &Image) -> [[f32; 3]; 3] {
    [19, 31, 68].map(|center| {
        let mut sum = [0.; 3];
        for x in center - 2..center + 2 {
            for y in 24..40 {
                let rgb = image.at([x, y]);
                for c in 0..3 {
                    assert!(rgb[c].is_finite());
                    sum[c] += rgb[c] / 64.;
                }
            }
        }
        sum
    })
}

fn settled(r: &mut Rig, start: u32) -> [[f32; 3]; 3] {
    settle_and_count(r, start).0
}

fn settle_and_count(r: &mut Rig, start: u32) -> ([[f32; 3]; 3], u32) {
    let mut probes = 0;
    for frame in start..start + 512 {
        r.render(frame);
        if frame % 8 == 7 {
            r.gpu
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let reports = r.renderer.take_dynamic_gi_reports(&r.gpu.device);
            probes += reports.iter().map(|r| r.traced_probes).sum::<u32>();
            if reports.last().is_some_and(|r| r.paused) {
                let result = sample(&r.read(DiagnosticTarget::Composite));
                eprintln!("frame {frame}, {probes} traced probes, settled {result:?}");
                return (result, probes);
            }
        }
    }
    panic!("GI did not converge after frame {start}");
}

#[derive(Clone, Copy, PartialEq)]
enum Receiver {
    Mirror,
    Wall,
}

fn stripe(gpu: &Gpu, hardware: bool, receiver: Receiver) {
    let wall = receiver == Receiver::Wall;
    let mut r = room(gpu, hardware, 0.045, wall);
    if wall {
        r.views[0].settings.diagnostics.dynamic_gi = false;
        r.views[0].settings.screen_space_reflections = ScreenSpaceReflections::Off;
        r.views[0].settings.world_space_reflections = WorldSpaceReflections::Off;
    }
    let measure = |r: &mut Rig, start| {
        // Compare equal response intervals, including the transition
        // back to authored light. The blocker test follows GI to pause.
        let frames = if wall { 48 } else { 16 };
        for frame in start..start + frames {
            r.render(frame);
        }
        let image = sample(&r.read(DiagnosticTarget::Composite));
        eprintln!("frame {start}, receivers {image:?}");
        image
    };
    // The authored map encodes disjoint stripes. Use its red channel
    // when removing the blue field, then switch to the blue control.
    let map = image::RgbaImage::from_fn(32, 32, |x, _| {
        image::Rgba([
            if (4..8).contains(&x) { 255 } else { 0 },
            0,
            if (8..12).contains(&x) { 255 } else { 0 },
            255,
        ])
    });
    let material = panel(
        &mut r,
        [-3., 3.],
        1.,
        1.,
        Material {
            emissive: [8., 0., 0.],
            emissive_texture: Some(MaterialTexture::new(0)),
            ..black()
        },
        Some(map),
    );
    let source = field(&mut r, material, [32; 2]);
    let phases = [0u32, 1].map(|phase| {
        let color = if phase == 0 {
            [8., 0., 0., 0.]
        } else {
            [0., 0., 8., 0.]
        };
        let left = 4 + 4 * phase;
        write(&mut r, &source, |x| {
            if (left..left + 4).contains(&x) {
                color
            } else {
                [0.; 4]
            }
        });
        // Planning or abandonment must not consume an in-place overwrite.
        r.render_unsubmitted(phase * 512);
        measure(&mut r, phase * 512)
    });
    if hardware {
        assert!(r.renderer.ray_tracing_stats().hardware > 0);
    }
    r.scene
        .set_ray_emission(&gpu.queue, material, None)
        .unwrap();
    r.scene.remove_shader_resource(source.1).unwrap();

    for (phase, actual) in phases.into_iter().enumerate() {
        if phase == 1 {
            let mut values = r.scene.material(material).unwrap();
            values.emission = [0., 0., 8.];
            r.scene.set_material(&gpu.queue, material, values).unwrap();
        }
        let expected = measure(&mut r, 1024 + phase as u32 * 512);
        let channel = phase * 2;
        let region = if wall { 2 } else { phase };
        let reference = expected[region][channel];
        assert!(reference > if wall { 0.01 } else { 5. });
        assert!(
            (actual[region][channel] / reference - 1.).abs() < 0.12,
            "{actual:?} vs {expected:?}"
        );
        assert!(actual[region][2 - channel] < 0.05 * reference);
        assert!(expected[region][2 - channel] < 0.05 * reference);
        if !wall {
            assert!(actual[1 - phase][channel] < 0.1 && expected[1 - phase][channel] < 0.1);
        }
    }
}

fn hardware_stripe(receiver: Receiver) {
    if let Some(gpu) = rig::ray_gpu()
        && gpu
            .device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        stripe(&gpu, true, receiver);
    }
}

#[test]
fn offscreen_stripe_matches_mapped_wall_on_basic() {
    if let Some(gpu) = rig::floor_gpu() {
        stripe(&gpu, false, Receiver::Wall);
    }
}
#[test]
fn offscreen_stripe_matches_mapped_mirror_on_basic() {
    if let Some(gpu) = rig::floor_gpu() {
        stripe(&gpu, false, Receiver::Mirror);
    }
}
#[test]
fn offscreen_stripe_matches_mapped_wall_on_hardware() {
    hardware_stripe(Receiver::Wall);
}
#[test]
fn offscreen_stripe_matches_mapped_mirror_on_hardware() {
    hardware_stripe(Receiver::Mirror);
}

fn moving_vein(size: [u32; 2], period: u32, repeat: f32) {
    let Some(gpu) = rig::gpu() else { return };
    let mut r = room(&gpu, false, 0.15, false);
    // Integrate one repeat using midpoint samples, independent of cone
    // selection and the GPU mip builder. A vein is one source texel wide.
    let peak = 4. * f64::from(period);
    let samples = period * 32;
    let mean = (0..samples)
        .map(|i| {
            let u = (f64::from(i) + 0.5) / f64::from(samples);
            if u < 1. / f64::from(period) { peak } else { 0. }
        })
        .sum::<f64>()
        / f64::from(samples);
    let material = panel(
        &mut r,
        [-3., 3.],
        1.,
        repeat,
        Material {
            emissive: [mean as f32; 3],
            ..black()
        },
        None,
    );
    let mut reference = Vec::new();
    for frame in 0..32 {
        r.views[0].input.camera_cut = frame < 16;
        r.render(frame);
        reference.push(sample(&r.read(DiagnosticTarget::Composite))[0][0]);
    }
    // A shader ignoring the field must see black, never the control.
    let mut values = r.scene.material(material).unwrap();
    values.emission = [0.; 3];
    r.scene.set_material(&gpu.queue, material, values).unwrap();
    let field = field(&mut r, material, size);
    for cuts in [true, false] {
        let mut ratios = Vec::new();
        for phase in 0..16 {
            let offset = phase + if cuts { 0 } else { 16 };
            write(&mut r, &field, |x| {
                if x % period == (phase * 7) % period {
                    [peak as f32; 4]
                } else {
                    [0.; 4]
                }
            });
            r.views[0].input.camera_cut = cuts;
            r.render(32 + offset);
            let value = sample(&r.read(DiagnosticTarget::Composite))[0][0];
            let control = reference[offset as usize];
            assert!(control > 1.);
            ratios.push(value / control);
        }
        let avg = ratios.iter().sum::<f32>() / ratios.len() as f32;
        let variation =
            (ratios.iter().map(|x| (x - avg).powi(2)).sum::<f32>() / ratios.len() as f32).sqrt();
        eprintln!(
            "{size:?} cuts={cuts} vein / supersampled control {avg}, standard deviation {variation}"
        );
        assert!(
            (avg - 1.).abs() < 0.01
                && variation < 0.01
                && ratios.iter().all(|v| (*v - 1.).abs() < 0.02),
            "{ratios:?}"
        );
    }
}

#[test]
fn subpixel_hdr_vein_keeps_the_supersampled_mean_as_it_moves() {
    moving_vein([127; 2], 127, 256.);
}

// A cone spans at least 1/8 of the UV square. The row repeats every
// eighth of its width, even though the other axis never minifies.
#[test]
fn a_single_row_of_512_columns_filters_moving_veins() {
    moving_vein([512, 1], 64, 16.);
}

#[test]
fn a_single_row_of_128_columns_filters_moving_veins() {
    moving_vein([128, 1], 16, 16.);
}

fn abandoned_disable(submit: bool) {
    let Some(gpu) = rig::floor_gpu() else { return };
    let mut r = room(&gpu, false, 0.045, true);
    r.views[0].settings.screen_space_reflections = ScreenSpaceReflections::Off;
    r.views[0].settings.world_space_reflections = WorldSpaceReflections::Off;
    let material = panel(
        &mut r,
        [-3., 3.],
        1.,
        1.,
        Material {
            emissive: [6.; 3],
            emissive_texture: Some(MaterialTexture::new(0)),
            ..black()
        },
        Some(image::RgbaImage::from_pixel(
            2,
            2,
            image::Rgba([255, 0, 0, 255]),
        )),
    );
    let source = field(&mut r, material, [8; 2]);
    write(&mut r, &source, |_| [0., 0., 6., 1.]);
    let blue = settled(&mut r, 0)[2];
    assert!(blue[2] > 0.1 && blue[0] < 0.01, "{blue:?}");
    r.views[0].settings.dynamic_gi = DynamicGiQuality::Off;
    if submit {
        r.render_unfinished(512);
    } else {
        r.render_unsubmitted(512);
    }
    r.scene
        .set_ray_emission(&gpu.queue, material, None)
        .unwrap();
    r.scene.remove_shader_resource(source.1).unwrap();
    r.views[0].settings.dynamic_gi = DynamicGiQuality::High;
    r.render(512);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let reports = r.renderer.take_dynamic_gi_reports(&gpu.device);
    let first = reports.last().unwrap();
    eprintln!("resumed with {} probes", first.traced_probes);
    assert!(!first.paused && first.traced_probes > 0);
    let red = settled(&mut r, 513)[2];
    assert!(red[0] > 0.1 && red[2] < 0.01, "{red:?}");
}

#[test]
fn detach_after_dropped_disable_wakes_gi() {
    abandoned_disable(false);
}

#[test]
fn detach_after_submitted_unfinished_disable_wakes_gi() {
    abandoned_disable(true);
}

// A reflection-only renderer finishing after an overwrite or detach must not
// consume the pending GI invalidation needed by another paused GI renderer.
#[test]
fn reflection_only_renderer_does_not_swallow_gi_invalidation() {
    let Some(gpu) = rig::gpu() else { return };
    let mut r = room(&gpu, false, 0.045, true);
    r.views[0].settings.screen_space_reflections = ScreenSpaceReflections::Off;
    r.views[0].settings.world_space_reflections = WorldSpaceReflections::Off;
    let material = panel(
        &mut r,
        [-3., 3.],
        1.,
        1.,
        Material {
            emissive: [6.; 3],
            emissive_texture: Some(MaterialTexture::new(0)),
            ..black()
        },
        Some(image::RgbaImage::from_pixel(
            2,
            2,
            image::Rgba([255, 0, 0, 255]),
        )),
    );
    let source = field(&mut r, material, [8; 2]);
    write(&mut r, &source, |_| [0., 0., 6., 1.]);
    let blue = settled(&mut r, 0)[2];
    assert!(blue[2] > 0.1 && blue[0] < 0.01, "{blue:?}");

    let mut refl_renderer = sgl_3d::Renderer::new(&gpu.device);
    let mut refl_settings = r.views[0].settings;
    refl_settings.dynamic_gi = DynamicGiQuality::Off;
    refl_settings.world_space_reflections = WorldSpaceReflections::All;
    let mut refl_view = sgl_3d::View::new(
        &refl_renderer,
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba16Float,
        [64, 64],
        1.,
        &refl_settings,
    )
    .unwrap();
    let refl_output = gpu
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("refl-only output"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let mut run_refl_only = |scene: &mut sgl_3d::Scene, input: &sgl_3d::FrameInput| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        refl_renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            scene,
            &mut [sgl_3d::ViewFrame {
                view: &mut refl_view,
                input,
                settings: &refl_settings,
                output: sgl_3d::ViewOutput::Texture(&refl_output),
                timing: None,
            }],
        );
        gpu.queue.submit([encoder.finish()]);
        refl_renderer.finish_frame(scene);
    };

    // Phase 1: overwrite to green, finish on reflection-only renderer B, then resume GI renderer A.
    write(&mut r, &source, |_| [0., 6., 0., 1.]);
    let refl_input = r.views[0].input;
    run_refl_only(&mut r.scene, &refl_input);
    r.render(512);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let reports = r.renderer.take_dynamic_gi_reports(&gpu.device);
    let first = reports.last().unwrap();
    assert!(
        !first.paused && first.traced_probes > 0,
        "overwrite swallowed by reflection-only renderer: {first:?}"
    );
    let green = settled(&mut r, 513)[2];
    assert!(green[1] > 0.1 && green[2] < 0.01, "{green:?}");

    // Phase 2: detach back to authored red, finish on reflection-only renderer B, then resume GI renderer A.
    r.scene
        .set_ray_emission(&gpu.queue, material, None)
        .unwrap();
    run_refl_only(&mut r.scene, &refl_input);
    r.render(1024);
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let reports = r.renderer.take_dynamic_gi_reports(&gpu.device);
    let second = reports.last().unwrap();
    assert!(
        !second.paused && second.traced_probes > 0,
        "detach swallowed by reflection-only renderer: {second:?}"
    );
    let red = settled(&mut r, 1025)[2];
    assert!(red[0] > 0.1 && red[1] < 0.01, "{red:?}");
}

#[test]
fn mixed_views_leave_the_non_tracing_view_unchanged() {
    let Some(gpu) = rig::floor_gpu() else { return };
    let mut r = room(&gpu, false, 0.045, false);
    // A visible constant patch gives the second view a non-black control.
    panel(
        &mut r,
        [0.2, 1.],
        -1.,
        1.,
        Material {
            emissive: [0., 2., 0.],
            ..black()
        },
        None,
    );
    let lens = r.views[0].lens;
    let plain = r.add_view(lens, Antialiasing::Off);
    r.views[plain].settings.screen_space_reflections = ScreenSpaceReflections::Off;
    r.views[plain].settings.world_space_reflections = WorldSpaceReflections::Off;
    let m = panel(&mut r, [-3., 3.], 1., 1., black(), None);
    let a = field(&mut r, m, [8; 2]);
    let b = field(&mut r, m, [8; 2]);
    write(&mut r, &a, |_| [6., 0., 0., 1.]);
    write(&mut r, &b, |_| [0., 0., 6., 1.]);
    let mut baseline = None;
    for (step, id) in [None, Some(a.1), Some(b.1), Some(a.1), None]
        .into_iter()
        .enumerate()
    {
        r.scene.set_ray_emission(&gpu.queue, m, id).unwrap();
        r.views[0].input.camera_cut = true;
        r.views[plain].input.camera_cut = true;
        r.render(step as u32);
        let mirror = sample(&r.read(DiagnosticTarget::Composite))[0];
        let other = r.read_view(plain, DiagnosticTarget::Composite);
        eprintln!(
            "mixed step {step} mirror {mirror:?}, plain {:?}",
            sample(&other)[0]
        );
        assert!(sample(&other)[2][1] > 1.);
        assert!(baseline.get_or_insert_with(|| other.clone()) == &other);
        match id {
            Some(id) if id == a.1 => assert!(mirror[0] > 5. && mirror[2] < 0.01),
            Some(_) => assert!(mirror[2] > 5. && mirror[0] < 0.01),
            None => assert!(mirror[0] < 0.01 && mirror[2] < 0.01),
        }
    }
}

#[test]
fn an_excluded_panel_still_reflects_and_a_blocker_hides_it() {
    let Some(gpu) = rig::gpu() else { return };
    let mut r = room(&gpu, false, 0.045, true);
    let m = panel(&mut r, [-3., 3.], 1., 1., black(), None);
    let source = field(&mut r, m, [8; 2]);
    // A second user could light GI but is absent under the ray mask.
    let hidden = panel(
        &mut r,
        [-3., 3.],
        0.75,
        1.,
        Material {
            visibility_group: 2,
            ..black()
        },
        None,
    );
    r.views[0].input.visibility_mask &= !2;
    r.scene
        .set_ray_emission(&gpu.queue, hidden, Some(source.1))
        .unwrap();
    let shader = r
        .scene
        .add_shader(
            sgl_3d::ShaderSource {
                label: "procedural panel".into(),
                wgsl: r#"struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex { return v; }
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.emission=shader_input_0(vec2u(ctx.uv*8.)).rgb;
 return out;
}"#
                .into(),
            }
            .with_resources([source.1]),
        )
        .unwrap();
    let mut surface = r.scene.material(m).unwrap();
    surface.shader = Some(sgl_3d::MaterialShader {
        shader,
        displacement_bound: 0.,
    });
    r.scene.set_material(&gpu.queue, m, surface).unwrap();
    write(&mut r, &source, |_| [6., 0., 0., 1.]);
    let lit = settled(&mut r, 0);
    assert!(lit[0][0] > 5. && lit[2][0] > 0.1);
    let mut values = r.scene.material(m).unwrap();
    values.emits_into_gi = false;
    r.scene.set_material(&gpu.queue, m, values).unwrap();
    let excluded = settled(&mut r, 512);
    assert!(excluded[0][0] > 5. && excluded[2][0] < 0.01);
    write(&mut r, &source, |_| [0., 0., 6., 1.]);
    let (changed, probes) = settle_and_count(&mut r, 1024);
    assert_eq!(probes, 0, "an excluded edit woke the paused volume");
    assert!(changed[0][2] > 5. && changed[2][2] < 0.01);
    values.emits_into_gi = true;
    r.scene.set_material(&gpu.queue, m, values).unwrap();
    panel(&mut r, [-4., 4.], 0.5, 1., black(), None);
    let occluded = settled(&mut r, 1536);
    assert!(occluded[0][2] < 0.01 && occluded[2][2] < 0.01);
}

// The same unsplit panel has an opaque core over the first mirror sample
// and a translucent fringe over the second. No light reaches the wall
// except via the panel's secondary hits.
fn procedural(gpu: Gpu, hardware: bool) {
    let mut r = room(&gpu, hardware, 0.045, true);
    let alpha = image::RgbaImage::from_fn(32, 32, |x, _| {
        image::Rgba([255, 255, 255, if (4..8).contains(&x) { 255 } else { 32 }])
    });
    let material = panel(
        &mut r,
        [-3., 3.],
        1.,
        1.,
        Material {
            alpha: sgl_3d::AlphaMode::Blend {
                receives_screen_space_reflections: false,
                keeps_specular: false,
            },
            casts_directional_shadow: false,
            base_texture: Some(MaterialTexture::new(0)),
            ..black()
        },
        Some(alpha),
    );
    let bake = r
        .scene
        .add_ray_emission_shader(
            "struct RayEmissionParams { color:vec4f }
fn ray_emission(uv:vec2f,c:RayEmissionContext,p:RayEmissionParams)->vec3f {
 return select(p.color.rgb,p.color.bgr,c.time>=2.)*select(0.,1.,uv.x<0.5);
}",
            [32, 9],
        )
        .unwrap();
    r.scene
        .set_procedural_ray_emission(&gpu.queue, material, Some(bake))
        .unwrap();
    let set = |r: &mut Rig, rgb: [f32; 4]| {
        r.scene
            .set_ray_emission_parameters(&gpu.queue, bake, bytemuck::bytes_of(&rgb))
            .unwrap()
    };
    set(&mut r, [8., 0., 0., 0.]);
    r.render(0);
    let dark = sample(&r.read(DiagnosticTarget::Composite));
    assert!(dark[0][0] < 0.1 && dark[2][0] < 0.01);
    let mut values = r.scene.material(material).unwrap();
    values.ray_alpha_cutoff = Some(0.5);
    r.scene.set_material(&gpu.queue, material, values).unwrap();
    r.render_unsubmitted(1);
    for (start, channel) in [(1, 0), (120, 2), (240, 1)] {
        if channel == 1 {
            set(&mut r, [0., 8., 0., 0.]);
        }
        for frame in start..start + 6 {
            r.render(frame);
        }
        let lit = sample(&r.read(DiagnosticTarget::Composite));
        eprintln!("receivers {lit:?}");
        assert!(lit[0][channel] > 5. && lit[1][channel] < 0.1 && lit[2][channel] > 0.01);
        if hardware {
            assert!(r.renderer.ray_tracing_stats().hardware > 0);
        }
    }
    r.scene
        .set_procedural_ray_emission(&gpu.queue, material, None)
        .unwrap();
    r.scene.remove_ray_emission_shader(bake).unwrap();
}

#[test]
fn procedural_blend_on_basic() {
    if let Some(gpu) = rig::floor_gpu() {
        procedural(gpu, false);
    }
}
#[test]
fn procedural_blend_on_hardware() {
    if let Some(gpu) = rig::ray_gpu()
        && gpu
            .device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        procedural(gpu, true);
    }
}
