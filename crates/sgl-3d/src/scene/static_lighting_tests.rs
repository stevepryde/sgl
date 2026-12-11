//! Observe the real bake shaders in raster and secondary shading.
use super::*;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::Settings;
use crate::view::pipelines::GeometryPass;
use crate::{
    static_lighting::{AmbientCube, IrradianceAtlas, Lightmap},
    *,
};
use glam::camera;
use glam::{Mat4, Vec3};

fn receiver(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
) -> [f32; 4] {
    observe(
        device,
        queue,
        renderer,
        scene,
        input,
        &Settings::default(),
        r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {
 var cube:array<vec4<f32>,6>;
 output[0]=vec4(surface_fixed_irradiance(true,vec2(0.5),vec2(0.5),vec4(0.,0.,1.,1.),vec3(0.,1.,0.),true,false,cube),1.);
}
"#,
    )
}

/// Runs `observation` over the frame of `scene` that `input` describes,
/// prepared as a frame is, with the camera's lit group 0 and the scene's
/// group 1. The observation may trace rays where the frame does not, so it
/// updates the scene's rays itself.
fn observe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
    observation: &str,
) -> [f32; 4] {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("persistent irradiance receiver"),
        source: wgpu::ShaderSource::Wgsl(
            format!("{}\n{}", crate::shading::lit_compute_library(), observation).into(),
        ),
    });
    let observation_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("irradiance observation"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("actual scene lighting observation"),
                bind_group_layouts: &[
                    Some(renderer.test_lit_layout()),
                    Some(scene.scene_layout()),
                    None,
                    Some(&observation_layout),
                ],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &observation_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    renderer.prepare_test_frame(device, queue, scene, input, settings);
    scene.update_rays(queue, input.visibility_mask, false);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, renderer.test_camera_lit(), &[]);
        pass.set_bind_group(1, &scene.scene_group, &[]);
        pass.set_bind_group(3, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 16);
    queue.submit([encoder.finish()]);
    scene.finish_open_frame();
    let (send, recv) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |r| send.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    bytemuck::cast_slice::<u8, f32>(&readback.get_mapped_range(..).unwrap())
        .try_into()
        .unwrap()
}

/// The lit colour, binary16 RGBA, that the fused opaque pass draws over the
/// 64×64 pixels of `renderer` for the frame of `scene` that `input`
/// describes.
fn fused_lit_color(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
) -> Vec<u8> {
    let size = [64, 64];
    // Fused opaque attachments; lit color is location 4.
    let targets: Vec<_> = [
        shading::gbuffer::NORMAL,
        shading::gbuffer::MATERIAL_COATED,
        shading::gbuffer::MOTION,
        shading::gbuffer::F0,
        shading::gbuffer::COLOR,
        shading::gbuffer::ambient_format(device),
        shading::gbuffer::SOURCE_ID,
        shading::gbuffer::ANISOTROPY,
    ]
    .into_iter()
    .map(|format| view::targets::target(device, "fused opaque", size, format))
    .collect();
    let depth = view::targets::target(device, "fused depth", size, shading::gbuffer::DEPTH);
    renderer.prepare_test_frame(device, queue, scene, input, settings);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.encode_test_depth_prepass(scene, &mut encoder, &depth);
    {
        let attachments: Vec<_> = targets.iter().map(view::targets::attachment).collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        renderer.draw_test_camera(
            scene,
            &mut pass,
            GeometryPass::Fused {
                shadows: crate::shading::programs::CameraShadows::Maps,
                deferred_gi: false,
                targets: shading::gbuffer::GBufferTargets::ALL,
            },
        );
    }
    queue.submit([encoder.finish()]);
    scene.finish_open_frame();
    test_support::read(device, queue, targets[4].texture(), 8)
}

#[test]
fn lightmap_is_baked_until_baked_lighting_is_switched_off() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    pollster::block_on(async {
        let mut scene = Scene::new(&device, &queue);
        let (world, _) =
            test_support::add_static(&device, &queue, &mut scene, test_support::cube());
        let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
        let map = Lightmap {
            directionality: vec![],
            size: [2, 2],
            uv_scale_offset: [1., 1., 0., 0.],
            irradiance: vec![[0.12, 0., 0.28]; 4],
        };
        let mut frame = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            eye: Vec3::Z,
        });
        frame.diffuse_environment.intensity = 0.;
        frame.visibility_mask = 1;
        let absent = receiver(&device, &queue, &mut renderer, &mut scene, &frame);
        scene
            .set_lightmap(&device, &queue, &map, &world.materials)
            .unwrap();
        let clear = receiver(&device, &queue, &mut renderer, &mut scene, &frame);
        assert!(
            clear[0] > absent[0] + 0.01 && clear[2] > absent[2] + 0.01,
            "bake failed to supply both lamp colors"
        );
        frame.baked_lighting = false;
        let disabled = receiver(&device, &queue, &mut renderer, &mut scene, &frame);
        assert!(
            disabled[..3].iter().all(|v| *v == 0.),
            "runtime light switch left baked illumination active"
        );
        frame.baked_lighting = true;
        assert_eq!(
            receiver(&device, &queue, &mut renderer, &mut scene, &frame),
            clear,
            "reenabling lamps failed to restore bake"
        );
    });
}

// Plausible defects: the lightmap's sampler wraps X or clamps Y, the chart
// transform is dropped or misapplied, or the texels are not filtered. The
// oracle is `Lightmap`'s documented addressing, computed here: bilinear
// interpolation of the texels at the transformed material UV, with X clamped
// and Y wrapped. The texel values and filter weights are exact in RGBA16F and
// in 8-bit subtexel precision.
#[test]
fn lightmap_filters_bilinearly_with_x_clamped_and_y_repeated() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (world, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let mut renderer = TestRenderer::for_test(&device, &queue, [8, 8], &Settings::default());
    const SIZE: usize = 4;
    let texel = |x: usize, y: usize| (1 + x + SIZE * y) as f32;
    // Chart UV = material UV * (0.5, 2) + (0.25, -0.5).
    let transform = [0.5, 2., 0.25, -0.5];
    scene
        .set_lightmap(
            &device,
            &queue,
            &Lightmap {
                size: [SIZE as u32; 2],
                uv_scale_offset: transform,
                irradiance: (0..SIZE * SIZE)
                    .map(|i| [texel(i % SIZE, i / SIZE), 0., 0.])
                    .collect(),
                directionality: vec![],
            },
            &world.materials,
        )
        .unwrap();
    let filtered = |chart: [f32; 2]| {
        let position = chart.map(|v| v * SIZE as f32 - 0.5);
        let [x, y] = position.map(f32::floor);
        let [fx, fy] = [position[0] - x, position[1] - y];
        let at = |x: f32, y: f32| {
            texel(
                x.clamp(0., (SIZE - 1) as f32) as usize,
                (y as i32).rem_euclid(SIZE as i32) as usize,
            )
        };
        let row = |y: f32| at(x, y) * (1. - fx) + at(x + 1., y) * fx;
        row(y) * (1. - fy) + row(y + 1.) * fy
    };
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: Mat4::IDENTITY,
        eye: Vec3::Z,
    });
    // Interior, X beyond both edges, Y across the seam at 0 and 1, and Y a
    // whole repeat further on.
    for chart in [
        [0.4375, 0.625],
        [-0.5, 0.3125],
        [1.25, 0.5625],
        [0.5, 0.],
        [0.6875, 1.],
        [0.3125, 2.4375],
    ] {
        let uv = [
            (chart[0] - transform[2]) / transform[0],
            (chart[1] - transform[3]) / transform[1],
        ];
        let actual = observe(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &Settings::default(),
            &format!(
                r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 var cube:array<vec4<f32>,6>;
 output[0]=vec4(surface_fixed_irradiance(true,vec2<f32>({:?},{:?}),vec2(.5),vec4(0.,0.,1.,1.),vec3(0.,1.,0.),true,false,cube),1.);
}}
"#,
                uv[0], uv[1]
            ),
        );
        let expected = filtered(chart);
        assert!(
            (actual[0] - expected).abs() < expected * 1e-3,
            "chart UV {chart:?}: {} expected {expected}",
            actual[0]
        );
    }
}

#[test]
fn static_atlas_and_moving_cube_transport() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    pollster::block_on(async {
        let mut world = test_support::cube();
        world.materials[0].double_sided = true;
        world.meshes[0].vertices = [(-4., -4.), (-4., 4.), (4., 4.), (4., -4.)]
            .map(|(x, z)| asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.0; 4],
                lightmap_bounds: [0.25, 0.25, 0.75, 0.75],
                position: [x, 0., z],
                normal: [0., 1., 0.],
                uv: [0.; 2],
                color: [1.; 4],
                lightmap_uv: [(x + 4.) / 8., (z + 4.) / 8.],
            })
            .to_vec();
        world.meshes[0].indices = vec![0, 1, 2, 0, 2, 3];
        let mut scene = Scene::new(&device, &queue);
        let (world, _) = test_support::add_static(&device, &queue, &mut scene, world);
        let cube_model = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model;
        let mut renderer = TestRenderer::for_test(&device, &queue, [8, 8], &Settings::default());
        let settings = Settings::default();
        // Analytic irradiance from a unit point source one metre above the plane.
        // The atlas samples actual texel-center positions. A triangle-corner bake
        // would lose the bright interior by more than two orders of magnitude.
        let size = 17u32;
        let front = (0..size * size)
            .map(|i| {
                let x = ((i % size) as f32 + 0.5) / size as f32 * 8. - 4.;
                let z = ((i / size) as f32 + 0.5) / size as f32 * 8. - 4.;
                if x.abs() > 2. || z.abs() > 2. {
                    [9., 0., 0.]
                } else {
                    [
                        1. / (std::f32::consts::PI * (1. + x * x + z * z).powf(1.5)),
                        0.,
                        0.,
                    ]
                }
            })
            .collect();
        let back = (0..size * size)
            .map(|i| {
                let x = ((i % size) as f32 + 0.5) / size as f32 * 8. - 4.;
                let z = ((i / size) as f32 + 0.5) / size as f32 * 8. - 4.;
                [
                    0.,
                    0.,
                    2. / (std::f32::consts::PI * (1. + x * x + z * z).powf(1.5)),
                ]
            })
            .collect();
        scene
            .set_static_irradiance_atlas(
                &device,
                &queue,
                &IrradianceAtlas {
                    directionality: vec![],
                    back_directionality: vec![],
                    size: [size, size],
                    irradiance: front,
                    back_irradiance: back,
                },
            )
            .unwrap();
        let mut input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            eye: Vec3::Y * 5.,
        });
        let sample = |renderer: &mut TestRenderer,
                      scene: &mut Scene,
                      input: &FrameInput,
                      origin: Vec3,
                      direction: Vec3| {
            let observation = format!(
                r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 let origin=vec3<f32>({},{},{});let direction=vec3<f32>({},{},{});
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,100.)),SCENE_SIDES_AS_RASTER);
 let h=scene_decode_hit(raw,origin,direction);
 let normal=select(-h.geometric_normal,h.geometric_normal,h.front_face);
 output[0]=vec4(surface_fixed_irradiance(false,h.uv,h.lightmap_uv,h.lightmap_bounds,normal,h.front_face,(h.instance_flags&OBJECT_STATIC)==0u,objects[h.instance_id].baked_irradiance),select(0.,1.,h.hit));
}}
"#,
                origin.x, origin.y, origin.z, direction.x, direction.y, direction.z
            );
            observe(
                &device,
                &queue,
                renderer,
                scene,
                input,
                &settings,
                &observation,
            )
        };
        let center = sample(&mut renderer, &mut scene, &input, Vec3::Y * 5., -Vec3::Y);
        assert!(
            (center[0] - 1. / std::f32::consts::PI).abs() < 0.0002 && center[3] == 1.,
            "front interior lost: {center:?}"
        );
        let corner = sample(
            &mut renderer,
            &mut scene,
            &input,
            Vec3::new(3.9, 5., 3.9),
            -Vec3::Y,
        );
        assert_eq!(
            corner[0], 0.,
            "UV outside cropped chart picked up neighboring atlas illumination"
        );
        assert!(
            center[0] > corner[0] * 100.,
            "triangle interior pool collapsed to corner values"
        );
        let underside = sample(&mut renderer, &mut scene, &input, -Vec3::Y * 5., Vec3::Y);
        assert!(
            (underside[2] - 2. / std::f32::consts::PI).abs() < 0.0004 && underside[0] == 0.,
            "wrong atlas side: {underside:?}"
        );
        input.camera.eye = Vec3::new(900., 10., 100.);
        assert_eq!(
            center,
            sample(&mut renderer, &mut scene, &input, Vec3::Y * 5., -Vec3::Y),
            "camera moved a baked pool"
        );
        // A distant source straight above follows Lambert's cosine law: its
        // lobe is w=N, a=0, so +Y keeps the bake, 45 degrees receives cos 45
        // and +X/-Y receive nothing. Exercise the uploaded atlas and
        // lightmap, including back faces.
        scene
            .set_static_irradiance_atlas(
                &device,
                &queue,
                &IrradianceAtlas {
                    size: [2, 2],
                    irradiance: vec![[2., 1., 0.5]; 4],
                    back_irradiance: vec![[0.5, 1., 2.]; 4],
                    directionality: vec![[0.5, 0.625, 0.5, 0.]; 4],
                    back_directionality: vec![[0.5, 0.375, 0.5, 0.]; 4],
                },
            )
            .unwrap();
        scene
            .set_lightmap(
                &device,
                &queue,
                &Lightmap {
                    size: [2, 2],
                    uv_scale_offset: [1., 1., 0., 0.],
                    irradiance: vec![[2., 1., 0.5]; 4],
                    directionality: vec![[0.5, 0.625, 0.5, 0.]; 4],
                },
                &world.materials,
            )
            .unwrap();
        use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};
        for (lightmapped, front, normal, expected) in [
            (false, true, [0., 1., 0.], [2., 1., 0.5]),
            (
                false,
                true,
                [1., 1., 0.],
                [SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2 / 2.],
            ),
            (false, true, [1., 0., 0.], [0.; 3]),
            (false, true, [0., -1., 0.], [0.; 3]),
            (false, false, [0., -1., 0.], [0.5, 1., 2.]),
            (
                false,
                false,
                [0., -1., 1.],
                [FRAC_1_SQRT_2 / 2., FRAC_1_SQRT_2, SQRT_2],
            ),
            (false, false, [0., 1., 0.], [0.; 3]),
            (true, true, [0., 1., 0.], [2., 1., 0.5]),
            (
                true,
                true,
                [1., 1., 0.],
                [SQRT_2, FRAC_1_SQRT_2, FRAC_1_SQRT_2 / 2.],
            ),
            (true, true, [0., -1., 0.], [0.; 3]),
        ] {
            let actual = observe(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                &format!(
                    r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 var cube:array<vec4<f32>,6>;
 output[0]=vec4(surface_fixed_irradiance({lightmapped},vec2(.5),vec2(.5),vec4(0.,0.,1.,1.),vec3<f32>({},{},{}),{front},false,cube),1.);
}}
"#,
                    normal[0], normal[1], normal[2]
                ),
            );
            // Both maps store lobes as RGBA8: each component may round by half
            // a step, moving w by up to 4/255 per axis and a by up to 1/255.
            let n = Vec3::from(normal).normalize();
            let quantization = (4. * n.abs().element_sum() + 1.) / 255. * 2.;
            for channel in 0..3 {
                assert!(
                    (actual[channel] - expected[channel]).abs() < 0.005 + quantization,
                    "directional normal response lightmapped={lightmapped} front={front} n={normal:?}: {actual:?} expected {expected:?}"
                );
            }
        }
        // A fixed source above the moving cube lights its +Y face. Rotation
        // changes which authored face receives that light; the field stays world-aligned.
        let mut cube = AmbientCube::default();
        cube.irradiance[2] = [1. / std::f32::consts::PI, 0., 0.];
        let posed = |pose| InstanceState {
            model: cube_model,
            pose,
            visible: true,
            capture_visible: true,
        };
        let mut moving = None;
        for (rotation, origin, direction, expected) in [
            (glam::Quat::IDENTITY, Vec3::new(25., 0., 0.), -Vec3::X, 0.),
            (
                glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                Vec3::new(20., 5., 0.),
                -Vec3::Y,
                1. / std::f32::consts::PI,
            ),
        ] {
            let state = posed(Mat4::from_rotation_translation(rotation, Vec3::X * 20.));
            let instance = *moving.get_or_insert_with(|| {
                scene
                    .add_instance(&device, &queue, state, Mobility::Moving)
                    .unwrap()
            });
            scene.set_instance(&queue, instance, state).unwrap();
            scene
                .set_instance_baked_irradiance(&queue, instance, cube)
                .unwrap();
            let value = sample(&mut renderer, &mut scene, &input, origin, direction);
            assert!(
                (value[0] - expected).abs() < 0.0001 && value[3] == 1.,
                "field rotated with object: {value:?}"
            );
        }
        // A new instance at the removed one's index has no ambient cube.
        scene.remove_instance(moving.unwrap()).unwrap();
        scene
            .add_instance(
                &device,
                &queue,
                posed(Mat4::from_translation(Vec3::X * 20.)),
                Mobility::Moving,
            )
            .unwrap();
        assert_eq!(
            sample(
                &mut renderer,
                &mut scene,
                &input,
                Vec3::new(20., 5., 0.),
                -Vec3::Y
            )[0],
            0.,
            "a reused index retained another receiver field"
        );
    });
}

#[test]
fn moving_cube_uses_shaded_normals_in_raster_and_secondary() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    pollster::block_on(async {
        let mut model = test_support::cube();
        model.materials[0].base = [1.; 4];
        model.materials[0].metallic = 0.;
        model.materials[0].roughness = 0.5;
        model.materials[0].emissive = [0.; 3];
        model.meshes[0].vertices = [(-1., -1., -1.), (1., -1., 1.), (0., 1., 0.)]
            .map(|(x, y, bend)| asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.0; 4],
                position: [x, y, 0.],
                normal: Vec3::new(bend, 0., 1.).normalize().to_array(),
                uv: [(x + 1.) * 0.5, (y + 1.) * 0.5],
                color: [1.; 4],
                lightmap_uv: [0.; 2],
                lightmap_bounds: [0., 0., 1., 1.],
            })
            .to_vec();
        model.meshes[0].indices = vec![0, 1, 2];
        let mut mapped = model.clone();
        for v in &mut mapped.meshes[0].vertices {
            v.normal = [0., 0., 1.];
        }
        mapped.materials[0].normal_texture =
            Some(crate::asset::MaterialTexture::new(mapped.images.len()));
        mapped
            .images
            .push(crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
                2,
                2,
                image::Rgba([218, 128, 218, 255]),
            )));
        let mut scene = Scene::new(&device, &queue);
        let models =
            [model, mapped].map(|asset| scene.add_asset(&device, &queue, asset).unwrap().model);
        let mut moving = None;
        let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
        let settings = Settings::default();
        let mut cube = AmbientCube::default();
        cube.irradiance[0] = [1. / std::f32::consts::PI, 0., 0.];
        for model in [0, 1] {
            let state = InstanceState {
                model: models[model],
                pose: Mat4::IDENTITY,
                visible: true,
                capture_visible: true,
            };
            let instance = *moving.get_or_insert_with(|| {
                scene
                    .add_instance(&device, &queue, state, Mobility::Moving)
                    .unwrap()
            });
            scene.set_instance(&queue, instance, state).unwrap();
            scene
                .set_instance_baked_irradiance(&queue, instance, cube)
                .unwrap();
            // Far off, so raster's view toward the eye is the rays' -Z: a
            // surface's indirect diffuse weight follows its N.V.
            let eye_z = 1000.;
            let input = FrameInput::new(Camera {
                eye: Vec3::Z * eye_z,
                view: camera::rh::view::look_at_mat4(Vec3::Z * eye_z, Vec3::ZERO, Vec3::Y),
                projection: camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 1010., 0.1),
            });
            let bytes = fused_lit_color(
                (&device, &queue),
                &mut renderer,
                &mut scene,
                &input,
                &settings,
            );
            let mut responses = Vec::new();
            for pixel_x in [17u32, 46u32] {
                let pixel_y = 47u32;
                let x = (pixel_x as f32 + 0.5) / 32. - 1.;
                let y = 1. - (pixel_y as f32 + 0.5) / 32.;
                let raster = test_support::half(&bytes[((pixel_y * 64 + pixel_x) * 8) as usize..]);
                let observation = format!(
                    r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 let origin=vec3<f32>({x},{y},{eye_z});let direction=vec3(0.,0.,-1.);
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,2.*{eye_z})),SCENE_SIDES_AS_RASTER);
 let hit=scene_decode_hit(raw,origin,direction);
 output[0]=vec4(shade_ray_hit(hit,-direction,SHADOW_RECEIVER_CAPTURE,vec3(0.),0.),select(0.,1.,hit.hit));
}}
"#
                );
                let secondary = observe(
                    &device,
                    &queue,
                    &mut renderer,
                    &mut scene,
                    &input,
                    &settings,
                    &observation,
                );
                assert!(
                    secondary[3] == 1. && (raster - secondary[0]).abs() < 0.001,
                    "raster/secondary normal mismatch: model {model}, x {x}, {raster} vs {secondary:?}"
                );
                if model == 0 {
                    // Independently interpolate the authored normal directions.
                    // A flat geometric face has zero +X response everywhere;
                    // the right half's positive shading cosine must remain visible.
                    let top = (y + 1.) * 0.5;
                    let n = Vec3::new(
                        x / std::f32::consts::SQRT_2,
                        0.,
                        (1. - top) / std::f32::consts::SQRT_2 + top,
                    )
                    .normalize();
                    // The one rule's weight for a white dielectric, diffuse
                    // plus multiple scattering: what its split sum's single
                    // scattering (F0 0.04, F90 1) leaves.
                    let weight = 1. - test_support::ggx_albedo(n.z as f64, 0.5, 0.04, 1.) as f32;
                    let expected = weight * n.x.max(0.).powi(2) / std::f32::consts::PI;
                    assert!(
                        (raster - expected).abs() < 0.0003,
                        "bent-normal irradiance was flattened: {raster} vs {expected}"
                    );
                }
                responses.push(raster);
            }
            if model == 0 {
                assert!(
                    responses[0] < 0.0001 && responses[1] > 0.03,
                    "actual bent triangle lost directional shading: {responses:?}"
                );
            } else {
                assert!(
                    responses.iter().all(|v| *v > 0.1),
                    "normal map was ignored by fixed illumination: {responses:?}"
                );
            }
        }
    });
}

#[test]
fn fixed_bakes_use_material_normal_texels_in_raster_and_secondary() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    pollster::block_on(async {
        let mut model = test_support::cube();
        model.materials[0].base = [1.; 4];
        model.materials[0].double_sided = true;
        model.materials[0].metallic = 0.;
        model.materials[0].roughness = 0.5;
        model.materials[0].emissive = [0.; 3];
        model.meshes[0].vertices = [(-1., -1., -1.), (1., -1., 1.), (0., 1., 0.)]
            .map(|(x, y, bend)| asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.0; 4],
                position: [x, y, 0.],
                normal: Vec3::new(bend, 0., 1.).normalize().to_array(),
                uv: [(x + 1.) * 0.5, (y + 1.) * 0.5],
                color: [1.; 4],
                lightmap_uv: [0.; 2],
                lightmap_bounds: [0., 0., 1., 1.],
            })
            .to_vec();
        model.meshes[0].indices = vec![0, 1, 2];
        for vertex in &mut model.meshes[0].vertices {
            vertex.normal = [0., 0., 1.];
            vertex.lightmap_uv = [0.5; 2];
        }
        model.materials[0].normal_texture =
            Some(crate::asset::MaterialTexture::new(model.images.len()));
        // Two wide, constant normal regions avoid the filter seam. The tangent
        // follows +X, and these texels tilt the normal toward -X and +X.
        model
            .images
            .push(crate::asset::Image::Rgba8(image::RgbaImage::from_fn(
                8,
                2,
                |x, _| image::Rgba([if x < 4 { 37 } else { 218 }, 128, 218, 255]),
            )));
        let mut scene = Scene::new(&device, &queue);
        let (world, _) = test_support::add_static(&device, &queue, &mut scene, model);
        let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
        let settings = Settings::default();
        // Reference normal +Z sees E/PI=1/PI. The RGBA8-exact lobe
        // w=8*v.xyz-4, a=2*v.w responds with (a+w.n)/PI: about (1+n.x)/PI.
        let irradiance = [1. / std::f32::consts::PI, 0., 0.];
        let lobe = [159. / 255., 128. / 255., 128. / 255., 128. / 255.];
        scene
            .set_static_irradiance_atlas(
                &device,
                &queue,
                &IrradianceAtlas {
                    size: [2, 2],
                    irradiance: vec![irradiance; 4],
                    back_irradiance: vec![[0.; 3]; 4],
                    directionality: vec![lobe; 4],
                    back_directionality: vec![],
                },
            )
            .unwrap();
        for lightmapped in [false, true] {
            if lightmapped {
                scene
                    .set_lightmap(
                        &device,
                        &queue,
                        &Lightmap {
                            size: [2, 2],
                            uv_scale_offset: [1., 1., 0., 0.],
                            irradiance: vec![irradiance; 4],
                            directionality: vec![lobe; 4],
                        },
                        &world.materials,
                    )
                    .unwrap();
            }
            // Far off, so raster's view toward the eye is the rays' -Z: a
            // surface's indirect diffuse weight follows its N.V.
            let eye_z = 1000.;
            let input = FrameInput::new(Camera {
                eye: Vec3::Z * eye_z,
                view: camera::rh::view::look_at_mat4(Vec3::Z * eye_z, Vec3::ZERO, Vec3::Y),
                projection: camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 1010., 0.1),
            });
            let bytes = fused_lit_color(
                (&device, &queue),
                &mut renderer,
                &mut scene,
                &input,
                &settings,
            );
            let mut responses = Vec::new();
            for pixel_x in [17u32, 46u32] {
                let pixel_y = 47u32;
                let x = (pixel_x as f32 + 0.5) / 32. - 1.;
                let y = 1. - (pixel_y as f32 + 0.5) / 32.;
                let raster = test_support::half(&bytes[((pixel_y * 64 + pixel_x) * 8) as usize..]);
                let observation = format!(
                    r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 let origin=vec3<f32>({x},{y},{eye_z});let direction=vec3(0.,0.,-1.);
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,2.*{eye_z})),SCENE_SIDES_AS_RASTER);
 let hit=scene_decode_hit(raw,origin,direction);
 output[0]=vec4(shade_ray_hit(hit,-direction,SHADOW_RECEIVER_CAPTURE,vec3(0.),0.),select(0.,1.,hit.hit));
}}
"#
                );
                let secondary = observe(
                    &device,
                    &queue,
                    &mut renderer,
                    &mut scene,
                    &input,
                    &settings,
                    &observation,
                );
                assert!(
                    secondary[3] == 1. && (raster - secondary[0]).abs() < 0.001,
                    "raster/secondary normal mismatch: lightmapped {lightmapped}, x {x}, {raster} vs {secondary:?}"
                );
                let normal =
                    Vec3::new(if pixel_x < 32 { -181. } else { 181. }, 1., 181.).normalize();
                let response = 2. * lobe[3]
                    + Vec3::from_slice(&lobe[..3])
                        .map(|v| 8. * v - 4.)
                        .dot(normal);
                // The one rule's weight for a white dielectric, diffuse plus
                // multiple scattering: what its split sum's single scattering
                // (F0 0.04, F90 1) leaves at the normal's N.V.
                let weight = 1. - test_support::ggx_albedo(normal.z as f64, 0.5, 0.04, 1.) as f32;
                let expected = weight * response / std::f32::consts::PI;
                assert!(
                    (raster - expected).abs() < 0.002,
                    "fixed bake ignored material normal: lightmapped={lightmapped}, x={x}: {raster} vs {expected}"
                );
                responses.push(raster);
            }
            assert!(
                responses[1] > responses[0] * 5.,
                "fixed directional bake flattened normal texture: lightmapped={lightmapped}, {responses:?}"
            );
        }
    });
}

// A coat layers over everything beneath it: KHR_materials_clearcoat (Khronos
// glTF 8e69120, "Clearcoat" and "Implementation: Emission") weights the base,
// emission included, by 1 - clearcoat * F, F being the Schlick Fresnel
// 0.04 + 0.96 (1 - cos)^5 at the coat normal's cosine to the view. Plausible
// defects: a term beneath the coat left whole, as baked diffuse was, or
// dimmed at another cosine or weight, in raster or in a ray hit. The oracle
// is that formula at the cosine each view's geometry gives. Binary16 colour
// puts each ratio within 0.001 of it; a term left whole is 0.04 off or more.
#[test]
fn a_coat_dims_baked_diffuse_and_emission_by_its_fresnel() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut model = test_support::cube();
    model.materials[0].base = [0.5, 0.5, 0.5, 1.];
    model.materials[0].metallic = 0.;
    model.materials[0].roughness = 0.5;
    model.materials[0].coat_roughness = 0.1;
    // A square on z = 0 facing +Z.
    model.meshes[0].vertices = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .map(|(x, y)| asset::Vertex {
            uv1: [0.0; 2],
            tangent: [0.; 4],
            position: [x, y, 0.],
            normal: [0., 0., 1.],
            uv: [(x + 1.) * 0.5, (y + 1.) * 0.5],
            color: [1.; 4],
            lightmap_uv: [0.5; 2],
            lightmap_bounds: [0., 0., 1., 1.],
        })
        .to_vec();
    model.meshes[0].indices = vec![0, 1, 2, 0, 2, 3];
    let mut scene = Scene::new(&device, &queue);
    let (world, _) = test_support::add_static(&device, &queue, &mut scene, model);
    let material = world.materials[0];
    scene
        .set_lightmap(
            &device,
            &queue,
            &Lightmap {
                size: [2, 2],
                uv_scale_offset: [1., 1., 0., 0.],
                irradiance: vec![[1., 0.5, 0.25]; 4],
                directionality: vec![],
            },
            &world.materials,
        )
        .unwrap();
    let settings = Settings::default();
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &settings);
    let fresnel = |cosine: f32| 0.04 + 0.96 * (1. - cosine).powi(5);
    // Head-on, and at a cosine of 0.3 between the square's normal and the
    // camera's backward axis.
    for cosine in [1f32, 0.3] {
        let backward = Vec3::new((1. - cosine * cosine).sqrt(), 0., cosine);
        let eye = backward * 3.;
        let view = camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        let mut input = FrameInput::new(Camera {
            eye,
            view,
            projection: camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 10., 0.1),
        });
        // Pixel (32, 32)'s centre on the camera's plane. Raster's view is
        // the orthographic camera's backward axis, a ray hit's back along
        // its ray, which runs along that axis too.
        let start = view
            .inverse()
            .transform_point3(Vec3::new(1. / 64., -1. / 64., 0.));
        let observation = format!(
            r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {{
 let origin=vec3<f32>({:?},{:?},{:?});let direction=vec3<f32>({:?},{:?},{:?});
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,10.)),SCENE_SIDES_AS_RASTER);
 let hit=scene_decode_hit(raw,origin,direction);
 output[0]=vec4(shade_ray_hit(hit,-direction,SHADOW_RECEIVER_CAPTURE,vec3(0.),0.),select(0.,1.,hit.hit));
}}
"#,
            start.x, start.y, start.z, -backward.x, -backward.y, -backward.z
        );
        for (term, baked_lighting, emission) in [
            ("baked diffuse", true, [0.; 3]),
            ("emission", false, [0.3, 0.6, 0.9]),
        ] {
            input.baked_lighting = baked_lighting;
            let [bare, coated] = [0., 1.].map(|coat| {
                let mut values = scene.material(material).unwrap();
                values.clearcoat = coat;
                values.emission = emission;
                scene.set_material(&queue, material, values).unwrap();
                let bytes = fused_lit_color(
                    (&device, &queue),
                    &mut renderer,
                    &mut scene,
                    &input,
                    &settings,
                );
                let pixel = &bytes[(32 * 64 + 32) * 8..];
                // The clear is black; lit colour's alpha holds the multiple
                // scattering's share of its ambient light, not coverage.
                assert!(
                    (0..3).any(|c| test_support::half(&pixel[c * 2..]) > 0.),
                    "square not drawn"
                );
                let hit = observe(
                    &device,
                    &queue,
                    &mut renderer,
                    &mut scene,
                    &input,
                    &settings,
                    &observation,
                );
                assert_eq!(hit[3], 1., "ray missed the square");
                [
                    [0, 1, 2].map(|c| test_support::half(&pixel[c * 2..])),
                    [hit[0], hit[1], hit[2]],
                ]
            });
            for (path, cosine, bare, coated) in [
                ("raster", cosine, bare[0], coated[0]),
                ("ray hit", cosine, bare[1], coated[1]),
            ] {
                let expected = 1. - fresnel(cosine);
                for c in 0..3 {
                    let ratio = coated[c] / bare[c];
                    assert!(
                        (ratio - expected).abs() < 0.004,
                        "{term} under a coat, {path} at cosine {cosine}: {coated:?} / {bare:?} is {ratio}, not {expected}"
                    );
                }
            }
        }
    }
}

// A compressed atlas shades exactly as the float atlas holding what its blocks
// decode to, times its scale. Every BC6H block is mode 11 (one region, 10-bit
// endpoints) with both endpoints (495, 0, 0) and zero indices, which the D3D11
// BC6H format decodes to (1, 0, 0); every BC7 block is mode 6 with both
// endpoints (128, 160, 128, 0) and zero indices. At scale 0.5 the frame must
// match float irradiance (0.5, 0, 0) with those directionality bytes, and
// differ from a black atlas.
#[test]
fn compressed_static_atlas_shades_as_its_decoded_float_atlas_times_its_scale() {
    use crate::static_lighting::{CompressedIrradianceAtlas, IrradianceAtlas};
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return;
    }
    const SIZE: [u32; 2] = [32, 24];
    let mut world = crate::test_support::cube();
    for v in &mut world.meshes[0].vertices {
        v.lightmap_uv = [0.5; 2];
    }
    world.materials[0].base = [0.5, 0.5, 0.5, 1.];
    world.materials[0].metallic = 0.;
    world.materials[0].roughness = 0.7;
    let mut scene = Scene::new(&device, &queue);
    crate::test_support::add_static(&device, &queue, &mut scene, world);
    let eye = Vec3::new(2.4, 2., 3.3);
    let mut input = FrameInput::new(Camera {
        eye,
        view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: perspective(55f32.to_radians(), SIZE[0] as f32 / SIZE[1] as f32, 0.1),
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.reflection_environment = EnvironmentLight {
        yaw: 0.,
        intensity: 0.,
    };
    input.camera_cut = true;
    let settings = Settings {
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8Unorm,
        SIZE,
        1.,
        &settings,
    )
    .unwrap();
    let output = view::targets::target(
        &device,
        "compressed atlas output",
        SIZE,
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let mut color = |scene: &mut Scene| {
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
        crate::test_support::read(&device, &queue, renderer.targets().color.texture(), 8)
    };
    let float = |rgb: [f32; 3]| IrradianceAtlas {
        size: [4, 4],
        irradiance: vec![rgb; 16],
        back_irradiance: vec![rgb; 16],
        directionality: vec![[128. / 255., 160. / 255., 128. / 255., 0.]; 16],
        back_directionality: vec![[128. / 255., 160. / 255., 128. / 255., 0.]; 16],
    };
    scene
        .set_static_irradiance_atlas(&device, &queue, &float([0.; 3]))
        .unwrap();
    let black = color(&mut scene);
    scene
        .set_static_irradiance_atlas(&device, &queue, &float([0.5, 0., 0.]))
        .unwrap();
    let expected = color(&mut scene);
    let bc6h = (0b00011u128 | 495 << 5 | 495 << 35).to_le_bytes();
    let bc7 = [128u128, 128, 160, 160, 128, 128, 0, 0]
        .iter()
        .enumerate()
        .fold(1u128 << 6, |block, (i, &c)| block | (c >> 1) << (7 + 7 * i))
        .to_le_bytes();
    scene
        .set_compressed_static_irradiance_atlas(
            &device,
            &queue,
            &CompressedIrradianceAtlas {
                size: [4, 4],
                irradiance: bc6h.repeat(2),
                directionality: bc7.repeat(2),
                scale: 0.5,
            },
        )
        .unwrap();
    let compressed = color(&mut scene);
    assert_ne!(expected, black, "the fixed atlas lights the cube");
    assert_eq!(compressed, expected);
}

// Plausible defects: a device of the Basic binding tier uploads a baked
// map's directionality, which nothing there binds (a 4096² lightmap's lobes
// are 64 MiB), or no longer validates it, so a content error depends on the
// device. The oracle is the same map without directionality on the same
// device: on a device of 47 sampled textures a stage, the highest S3D-1
// gives `Basic`, installing a lightmap and an irradiance atlas with
// directionality uploads the bytes installing them without it does, and
// malformed directionality is still refused.
#[test]
fn a_basic_device_validates_but_uploads_no_baked_directionality() {
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    let mut limits = crate::graphics_device::limits(&adapter);
    limits.max_sampled_textures_per_shader_stage = 47;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = (&device, &queue);
    let mut scene = Scene::new(device, queue);
    let lobes = vec![[0.5, 0.5, 0.5, 0.75]; 16];
    let lightmap = |directionality: Vec<[f32; 4]>| Lightmap {
        size: [4, 4],
        uv_scale_offset: [1., 1., 0., 0.],
        irradiance: vec![[0.5; 3]; 16],
        directionality,
    };
    let atlas = |directionality: Vec<[f32; 4]>| IrradianceAtlas {
        size: [4, 4],
        irradiance: vec![[0.5; 3]; 16],
        back_irradiance: vec![[0.25; 3]; 16],
        back_directionality: directionality.clone(),
        directionality,
    };
    let uploaded = |scene: &mut Scene, install: &dyn Fn(&mut Scene)| {
        let before = crate::counters::snapshot();
        install(scene);
        crate::counters::snapshot().since(&before).uploaded_bytes()
    };
    let set_lightmap = |map: Lightmap| {
        move |scene: &mut Scene| scene.set_lightmap(device, queue, &map, &[]).unwrap()
    };
    let set_atlas = |map: IrradianceAtlas| {
        move |scene: &mut Scene| {
            scene
                .set_static_irradiance_atlas(device, queue, &map)
                .unwrap();
        }
    };
    assert_eq!(
        uploaded(&mut scene, &set_lightmap(lightmap(lobes.clone()))),
        uploaded(&mut scene, &set_lightmap(lightmap(Vec::new()))),
        "a lightmap's directionality"
    );
    assert_eq!(
        uploaded(&mut scene, &set_atlas(atlas(lobes.clone()))),
        uploaded(&mut scene, &set_atlas(atlas(Vec::new()))),
        "an irradiance atlas's directionality"
    );
    assert!(matches!(
        scene.set_lightmap(device, queue, &lightmap(vec![[2.; 4]; 16]), &[]),
        Err(SceneError::InvalidDirectionality)
    ));
}

/// A 2 m square on z = 0 facing +Z, of a grey Lambertian material with no
/// specular reflection (`KHR_materials_specular`'s factor 0: F0 and F90 are
/// 0), so the one rule's diffuse weight is its albedo, 0.5, exactly; and a
/// frame of a uniform environment of radiance 0.5, seen head-on through an
/// orthographic camera, with no lights.
fn lambertian_square(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
) -> (asset::Asset, FrameInput) {
    let mut model = test_support::cube();
    model.materials[0].base = [0.5, 0.5, 0.5, 1.];
    model.materials[0].metallic = 0.;
    model.materials[0].specular = 0.;
    model.materials[0].roughness = 1.;
    model.materials[0].emissive = [0.; 3];
    model.meshes[0].vertices = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .map(|(x, y)| asset::Vertex {
            uv1: [0.0; 2],
            tangent: [0.; 4],
            position: [x, y, 0.],
            normal: [0., 0., 1.],
            uv: [(x + 1.) * 0.5, (y + 1.) * 0.5],
            color: [1.; 4],
            lightmap_uv: [0.; 2],
            lightmap_bounds: [0., 0., 1., 1.],
        })
        .to_vec();
    model.meshes[0].indices = vec![0, 1, 2, 0, 2, 3];
    let radiance: Vec<u8> = [0.5f32, 0.5, 0.5, 1.]
        .iter()
        .flat_map(|&value| test_support::to_half(value).to_le_bytes())
        .collect();
    let environment = scene
        .add_environment(
            device,
            queue,
            &test_support::environment([255; 4], &radiance),
        )
        .unwrap();
    let eye = Vec3::Z * 3.;
    let mut input = FrameInput::new(Camera {
        eye,
        view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 10., 0.1),
    });
    input.environment = crate::FrameEnvironment::Map(environment);
    (model, input)
}

/// The square's lit colour at the frame's centre pixel.
fn square_color(
    gpu: (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
) -> [f32; 3] {
    let bytes = fused_lit_color(gpu, renderer, scene, input, &Settings::default());
    let pixel = &bytes[(32 * 64 + 32) * 8..];
    [0, 1, 2].map(|c| test_support::half(&pixel[c * 2..]))
}

/// A hemisphere fill of sky and ground colour 1 at intensity 0.5: irradiance
/// 0.5 on any normal (`HemisphereLight`), so E / PI = 0.5 / PI.
const FILL: HemisphereLight = HemisphereLight {
    sky_color: [1.; 3],
    ground_color: [1.; 3],
    intensity: 0.5,
};

// D-56: a chart adds to the frame's ambient. Plausible defects: a charted
// receiver drops the frame's ambient (Bevy's lightmapped meshes drop the
// environment's diffuse light), or one of its two terms, or the chart. The
// oracle, by hand: a uniform environment of radiance L = 0.5 gives any plane
// irradiance E = PI L, and a Lambertian surface of albedo 0.5 with no
// specular reflects 0.5 E / PI = 0.5 L = 0.25. Under an all-zero lightmap
// that is its colour; under a lightmap of 0.25 (irradiance / PI) and the
// fill (E / PI = 0.5 / PI) it is 0.5 (0.25 + 0.5 + 0.5 / PI) = 0.45458.
// Binary16 colour rounds each by at most 0.00013, and a dropped term is
// 0.08 off or more, so a tolerance of 0.0005 tells them apart.
#[test]
fn a_lightmapped_surface_adds_its_chart_to_the_frames_ambient() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let (model, mut input) = lambertian_square(gpu, &mut scene);
    let (world, _) = test_support::add_static(&device, &queue, &mut scene, model);
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
    let fill = 0.5 / std::f32::consts::PI;
    for (chart, hemisphere, expected) in [
        (0., HemisphereLight::default(), 0.5 * 0.5),
        (0.25, FILL, 0.5 * (0.25 + 0.5 + fill)),
    ] {
        let map = Lightmap {
            directionality: vec![],
            size: [2, 2],
            uv_scale_offset: [1., 1., 0., 0.],
            irradiance: vec![[chart; 3]; 4],
        };
        scene
            .set_lightmap(&device, &queue, &map, &world.materials)
            .unwrap();
        input.hemisphere_light = hemisphere;
        let color = square_color(gpu, &mut renderer, &mut scene, &input);
        assert!(
            color.iter().all(|c| (c - expected).abs() < 0.0005),
            "chart {chart}, fill {hemisphere:?}: {color:?}, expected {expected}"
        );
    }
}

// Plausible defects (sgl#945): an instance with a material override drawn
// with a material of its own that `set_lightmap` never reaches, so it loses
// its baked light when a bake is installed or replaced, or keeps a replaced
// bake's; the override's tint applied to one of the two lights alone. The
// oracle, by hand, as for a chart above: the Lambertian square of albedo 0.5
// under an override of tint t reflects 0.5 t (L + chart), the uniform
// environment's L = 0.5 and the chart's irradiance / PI, whichever of the
// bake and the override came first: 0.375 t under a chart of 0.25 and 0.5 t
// under one of 0.5. A dropped chart is 0.125 t off or more.
#[test]
fn a_lightmap_lights_an_instance_with_a_material_override() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let (model, input) = lambertian_square(gpu, &mut scene);
    let (world, instance) = test_support::add_static(&device, &queue, &mut scene, model);
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
    let tint = [0.5, 1., 0.25];
    let tinted = Some(MaterialOverride {
        tint,
        ..MaterialOverride::default()
    });
    // The override in place when each bake is installed, then cleared and
    // set again over the second bake.
    for (step, (chart, over)) in [
        (Some(0.25), tinted),
        (Some(0.5), tinted),
        (None, None),
        (None, tinted),
    ]
    .into_iter()
    .enumerate()
    {
        scene
            .set_instance_material_override(&queue, instance, over)
            .unwrap();
        if let Some(chart) = chart {
            let map = Lightmap {
                directionality: vec![],
                size: [2, 2],
                uv_scale_offset: [1., 1., 0., 0.],
                irradiance: vec![[chart; 3]; 4],
            };
            scene
                .set_lightmap(&device, &queue, &map, &world.materials)
                .unwrap();
        }
        let light = 0.5 + if step == 0 { 0.25 } else { 0.5 };
        let tint = over.map_or([1.; 3], |over| over.tint);
        let color = square_color(gpu, &mut renderer, &mut scene, &input);
        for channel in 0..3 {
            let expected = 0.5 * tint[channel] * light;
            assert!(
                (color[channel] - expected).abs() < 0.0005,
                "step {step}, channel {channel}: {color:?}, expected {expected}"
            );
        }
    }
}

// D-56: a moving instance's ambient cube adds to the frame's ambient, which
// an unset cube, black, leaves whole. Plausible defects: the cube replaces
// the frame's ambient, or one of its terms, or a moving instance without a
// cube takes none. The oracle, by hand, as for a chart above: the
// environment and the fill give 0.5 (0.5 + 0.5 / PI) = 0.32958 without a
// cube, and a cube of 0.25 (irradiance / PI) on every face adds 0.5 × 0.25,
// to 0.45458.
#[test]
fn a_moving_instances_ambient_cube_adds_to_the_frames_ambient() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let (model, mut input) = lambertian_square(gpu, &mut scene);
    let model = scene.add_asset(&device, &queue, model).unwrap().model;
    let instance = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model,
                pose: Mat4::IDENTITY,
                visible: true,
                capture_visible: true,
            },
            Mobility::Moving,
        )
        .unwrap();
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
    input.hemisphere_light = FILL;
    let ambient = 0.5 + 0.5 / std::f32::consts::PI;
    for (cube, expected) in [(None, 0.5 * ambient), (Some(0.25), 0.5 * (0.25 + ambient))] {
        if let Some(face) = cube {
            scene
                .set_instance_baked_irradiance(
                    &queue,
                    instance,
                    AmbientCube {
                        irradiance: [[face; 3]; 6],
                    },
                )
                .unwrap();
        }
        let color = square_color(gpu, &mut renderer, &mut scene, &input);
        assert!(
            color.iter().all(|c| (c - expected).abs() < 0.0005),
            "cube {cube:?}: {color:?}, expected {expected}"
        );
    }
}

/// A square over x and y in -1..1 at z = 0 facing +Z, for an orthographic
/// camera looking down -Z at 64 by 64 pixels: its first UV set runs from
/// (0, 0) at the view's top left to (1, 1) at its bottom right, its second
/// from `second.0` to `second.1`.
fn two_set_square(second: ([f32; 2], [f32; 2])) -> (Vec<asset::Vertex>, Vec<u32>) {
    let vertices = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .map(|(x, y): (f32, f32)| {
            let share = [(x + 1.) * 0.5, (1. - y) * 0.5];
            asset::Vertex {
                position: [x, y, 0.],
                normal: [0., 0., 1.],
                uv: share,
                uv1: [0, 1]
                    .map(|axis| second.0[axis] + share[axis] * (second.1[axis] - second.0[axis])),
                color: [1.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                ..bytemuck::Zeroable::zeroed()
            }
        })
        .to_vec();
    (vertices, vec![0, 1, 2, 0, 2, 3])
}

/// The camera `two_set_square` is drawn for.
fn square_camera() -> Camera {
    let eye = Vec3::Z * 3.;
    Camera {
        eye,
        view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: camera::rh::proj::directx::orthographic(-1., 1., -1., 1., 10., 0.1),
    }
}

// A ray hit's surface reads each map where its slot samples, as a raster
// fragment does (Material map coordinates): surface_ray.wgsl's
// `ray_base_color` and `ray_emission`, where `scene::rays::map_uv_tests`
// checks the hit's decode and one resolution. Plausible defect:
// surface_ray.wgsl sampling a map at the hit's first UV set whatever its
// slot names, or raster and ray hits resolving a slot differently. An unlit
// square shows the labelled image twice: its base map (red) on the second
// set through KHR_texture_transform's first worked example, which reads the
// image at (0.5 v, 1 - 0.5 u), and its emission map (green) on the first set
// through the second example, at (u, 1 - v). The oracle is those texels
// (`magnified`), for the frame's pixel and for a ray through its centre, at
// pixels where each differs from the texel the first set, and the second
// set untransformed, would give.
#[test]
fn a_ray_hits_maps_read_where_their_slots_sample_as_raster_does() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let second = ([0.9, 0.8], [0.1, 0.05]);
    let nearest = asset::Sampler {
        mag_filter: asset::TextureFilter::Nearest,
        ..Default::default()
    };
    let mut model = test_support::cube();
    (model.meshes[0].vertices, model.meshes[0].indices) = two_set_square(second);
    model.images = vec![test_support::labelled()];
    model.materials[0] = asset::Material {
        base: [1., 0., 0., 1.],
        emissive: [0., 1., 0.],
        unlit: true,
        base_texture: Some(asset::MaterialTexture {
            sampler: nearest,
            uv_set: asset::UvSet::Uv1,
            transform: asset::UvTransform {
                offset: [0., 1.],
                rotation: std::f32::consts::FRAC_PI_2,
                scale: [0.5, 0.5],
            },
            ..asset::MaterialTexture::new(0)
        }),
        emissive_texture: Some(asset::MaterialTexture {
            sampler: nearest,
            transform: asset::UvTransform {
                offset: [0., 1.],
                rotation: 0.,
                scale: [1., -1.],
            },
            ..asset::MaterialTexture::new(0)
        }),
        ..Default::default()
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, model);
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
    let mut input = FrameInput::new(square_camera());
    input.backdrop = crate::Backdrop::Color([0.; 3]);
    let bytes = fused_lit_color(gpu, &mut renderer, &mut scene, &input, &Settings::default());
    // Two pixels' rays in one dispatch: each hit's base red and emission
    // green.
    let pixels = [[8u32, 12], [36, 10]];
    let [a, b] = pixels.map(|pixel| {
        let x = (pixel[0] as f32 + 0.5) / 32. - 1.;
        let y = 1. - (pixel[1] as f32 + 0.5) / 32.;
        format!("vec3<f32>({x},{y},3.)")
    });
    let observation = format!(
        r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
fn observed(origin:vec3<f32>)->vec2<f32> {{
 let direction=vec3(0.,0.,-1.);
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,10.)),SCENE_SIDES_AS_RASTER);
 let hit=scene_decode_hit(raw,origin,direction);
 let m=scene_material(hit.material_word);
 return vec2(ray_base_color(hit,m,RayCone(0.,1.)).r,ray_emission(hit,m,RayCone(0.,1.)).g);
}}
@compute @workgroup_size(1) fn observe() {{
 output[0]=vec4(observed({a}),observed({b}));
}}
"#
    );
    let rays = observe(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &Settings::default(),
        &observation,
    );
    for (index, pixel) in pixels.into_iter().enumerate() {
        let [s, t] = pixel.map(|c| (c as f32 + 0.5) / 64.);
        let [u1, v1] = [
            second.0[0] + s * (second.1[0] - second.0[0]),
            second.0[1] + t * (second.1[1] - second.0[1]),
        ];
        let expected = [
            test_support::magnified([0.5 * v1, 1. - 0.5 * u1], nearest),
            test_support::magnified([s, 1. - t], nearest),
        ];
        // What a map would read at the first set, at the second
        // untransformed and at the first through the base map's transform.
        let first = test_support::magnified([s, t], nearest);
        let untransformed = test_support::magnified([u1, v1], nearest);
        let first_transformed = test_support::magnified([0.5 * t, 1. - 0.5 * s], nearest);
        assert!(
            [first, untransformed, first_transformed]
                .iter()
                .all(|wrong| (expected[0] - wrong).abs() > 0.01)
                && (expected[1] - first).abs() > 0.01,
            "pixel {pixel:?} cannot tell the sets apart"
        );
        let at = ((pixel[1] * 64 + pixel[0]) * 8) as usize;
        let raster = [0, 1].map(|c| test_support::half(&bytes[at + c * 2..]));
        for channel in 0..2 {
            let ray = rays[index * 2 + channel];
            assert!(
                (raster[channel] - expected[channel]).abs() < 0.01
                    && (ray - expected[channel]).abs() < 0.01,
                "pixel {pixel:?}, channel {channel}: raster {}, ray {ray}, expected {}",
                raster[channel],
                expected[channel]
            );
        }
    }
}

// The lightmap and the irradiance atlas keep their own coordinates,
// whatever a material's maps sample (the lightmap chart is not a material
// UV set): the lightmap the mesh's first set through the chart's
// transform, the atlas its lightmap UV. Plausible defects: the lightmap
// addressed by a map's resolved coordinates (its transform, or the second
// set), or the second set's varying displacing the lightmap UV's. The
// square's base map, a white texel, is on the second set, whose
// coordinates differ everywhere from the first's, through a rotating and
// scaling transform. The lightmap's two columns hold 0.1 and 0.3
// (irradiance / PI), bilinearly filtered with X clamped (`Lightmap`), so
// at U the chart gives 0.1 + 0.2 (U - 0.25) / 0.5 between its texel
// centres, and a Lambertian surface of albedo 0.5 under the uniform
// environment of radiance 0.5 (as the test above) shows 0.5 (chart + 0.5).
// The atlas is the same map read at the lightmap UV, which the square
// holds mirrored in U, so its columns swap.
#[test]
fn a_lightmap_and_an_atlas_chart_keep_their_coordinates_whatever_a_map_samples() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let (mut model, input) = lambertian_square(gpu, &mut scene);
    (model.meshes[0].vertices, model.meshes[0].indices) = two_set_square(([3., 5.], [-2., 0.5]));
    for vertex in &mut model.meshes[0].vertices {
        vertex.lightmap_uv = [1. - vertex.uv[0], vertex.uv[1]];
    }
    model.images = vec![asset::Image::Rgba8(image::RgbaImage::from_pixel(
        1,
        1,
        image::Rgba([255; 4]),
    ))];
    model.materials[0].base_texture = Some(asset::MaterialTexture {
        uv_set: asset::UvSet::Uv1,
        transform: asset::UvTransform {
            offset: [0.3, 0.7],
            rotation: 1.,
            scale: [3., 0.5],
        },
        ..asset::MaterialTexture::new(0)
    });
    let (world, _) = test_support::add_static(&device, &queue, &mut scene, model);
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
    let columns = vec![[0.1; 3], [0.3; 3], [0.1; 3], [0.3; 3]];
    let chart = |u: f32| 0.1 + 0.2 * ((u - 0.25) / 0.5).clamp(0., 1.);
    let colors = |renderer: &mut TestRenderer, scene: &mut Scene| {
        let bytes = fused_lit_color(gpu, renderer, scene, &input, &Settings::default());
        [20usize, 44].map(|x| test_support::half(&bytes[(32 * 64 + x) * 8..]))
    };
    let us = [20.5 / 64., 44.5 / 64.];
    scene
        .set_lightmap(
            &device,
            &queue,
            &Lightmap {
                directionality: vec![],
                size: [2, 2],
                uv_scale_offset: [1., 1., 0., 0.],
                irradiance: columns.clone(),
            },
            &world.materials,
        )
        .unwrap();
    let lightmapped = colors(&mut renderer, &mut scene);
    for (color, u) in lightmapped.iter().zip(us) {
        let expected = 0.5 * (chart(u) + 0.5);
        assert!(
            (color - expected).abs() < 0.001,
            "the lightmap at U {u}: {color}, expected {expected}"
        );
    }
    // No material lightmapped: the atlas, at the lightmap UV, U mirrored.
    scene
        .set_lightmap(
            &device,
            &queue,
            &Lightmap {
                directionality: vec![],
                size: [2, 2],
                uv_scale_offset: [1., 1., 0., 0.],
                irradiance: columns.clone(),
            },
            &[],
        )
        .unwrap();
    scene
        .set_static_irradiance_atlas(
            &device,
            &queue,
            &IrradianceAtlas {
                directionality: vec![],
                back_directionality: vec![],
                size: [2, 2],
                irradiance: columns.clone(),
                back_irradiance: columns,
            },
        )
        .unwrap();
    let charted = colors(&mut renderer, &mut scene);
    for (color, u) in charted.iter().zip(us) {
        let expected = 0.5 * (chart(1. - u) + 0.5);
        assert!(
            (color - expected).abs() < 0.001,
            "the atlas at lightmap U {}: {color}, expected {expected}",
            1. - u
        );
    }
}

/// A square of side 0.8 centred at x `x` on z = 0 facing +Z in `material`,
/// with tangent `tangent`: its first and second UV sets are `first` and
/// `second` of its base coordinates (s, t), which run from (0, 0) at its
/// top left to (1, 1) at its bottom right, so U along +X and V along -Y.
fn mapped_square(
    x: f32,
    material: usize,
    tangent: [f32; 4],
    first: impl Fn([f32; 2]) -> [f32; 2],
    second: impl Fn([f32; 2]) -> [f32; 2],
) -> asset::CpuMesh {
    let vertices = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
        .map(|(u, v): (f32, f32)| {
            let base = [(u + 1.) * 0.5, (1. - v) * 0.5];
            asset::Vertex {
                position: [x + 0.4 * u, 0.4 * v, 0.],
                normal: [0., 0., 1.],
                tangent,
                uv: first(base),
                uv1: second(base),
                color: [1.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                ..bytemuck::Zeroable::zeroed()
            }
        })
        .to_vec();
    asset::CpuMesh {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
        material,
        deformation: Default::default(),
    }
}

// A ray hit takes a normal or bump map's texel on the frame of the
// coordinates it was sampled at, as raster does (Material map
// coordinates): `ray_normal` over `ray_slot_frame` and
// `map_uv_authored_frame`. Plausible defects: the hit's frame along the
// first set for a map on the second (its second-set derivatives taken from
// other vertices), the transform carried by M rather than its inverse, the
// bump step taken along the mesh's coordinates, or an authored frame used
// as it is under a rotation. The oracle is the contract's equivalence, in
// pairs: a map through a transform, or on the second set, gives the normal
// the same map gives untransformed on a mesh whose first set holds those
// coordinates (and, for the authored frame, their conformant tangent); and
// the transformed map's normal must differ from the untransformed one's on
// the base coordinates, or the pair tells nothing. Then a clearcoat normal
// map on the second set of an anisotropic material whose relief binding
// holds a bump map on that set, and no normal map: the authored frame is
// the first set's (the normal map's set, the first without one), so the
// coat takes its own coordinates' frame, as a coat normal map on the first
// set holding those coordinates does, and not the authored frame, as one on
// the first set of the base coordinates does. Ten squares, one ray each, in
// one dispatch, which compares them on the GPU.
#[test]
fn a_ray_hits_relief_frames_follow_their_slots_coordinates() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let transform = |offset: [f32; 2], rotation: f32, scale: [f32; 2]| asset::UvTransform {
        offset,
        rotation,
        scale,
    };
    let slanted = transform([0.1, 0.3], 2.2, [2., 3.]);
    let bumped = transform([0.2, 1.3], 0.7, [1.5, -1.]);
    let turned = transform([0., 0.], 0.9, [1., 1.]);
    let through = |t: asset::UvTransform| {
        move |[u, v]: [f32; 2]| {
            let (sin, cos) = t.rotation.sin_cos();
            [
                t.scale[0] * cos * u + t.scale[1] * sin * v + t.offset[0],
                -t.scale[0] * sin * u + t.scale[1] * cos * v + t.offset[1],
            ]
        }
    };
    let base = |uv: [f32; 2]| uv;
    let mirrored = |[u, v]: [f32; 2]| [1. - u, v];
    let map = |image, uv_set, transform| {
        Some(asset::MaterialTexture {
            uv_set,
            transform,
            ..asset::MaterialTexture::new(image)
        })
    };
    let identity = asset::UvTransform::IDENTITY;
    let normal = |slot| asset::Material {
        metallic: 0.,
        roughness: 1.,
        normal_texture: slot,
        ..Default::default()
    };
    let bump = |slot| asset::Material {
        metallic: 0.,
        roughness: 1.,
        bump_texture: slot,
        bump_scale: 0.3,
        ..Default::default()
    };
    let anisotropic = |slot| asset::Material {
        anisotropy_strength: 1e-3,
        ..normal(slot)
    };
    let coated = |anisotropy_strength, bump_texture, coat_normal_texture| asset::Material {
        metallic: 0.,
        roughness: 1.,
        anisotropy_strength,
        clearcoat: 1.,
        bump_texture,
        bump_scale: 0.3,
        coat_normal_texture,
        ..Default::default()
    };
    let quarter = |[u, v]: [f32; 2]| [v, 1. - u];
    let (rotation_sin, rotation_cos) = 0.9f32.sin_cos();
    let mut model = test_support::cube();
    model.materials = vec![
        normal(map(0, asset::UvSet::Uv0, identity)),
        normal(map(0, asset::UvSet::Uv1, slanted)),
        normal(map(0, asset::UvSet::Uv0, identity)),
        bump(map(1, asset::UvSet::Uv0, bumped)),
        bump(map(1, asset::UvSet::Uv0, identity)),
        anisotropic(map(0, asset::UvSet::Uv0, turned)),
        anisotropic(map(0, asset::UvSet::Uv0, identity)),
        coated(
            1e-3,
            map(1, asset::UvSet::Uv1, identity),
            map(0, asset::UvSet::Uv1, identity),
        ),
        coated(
            0.,
            map(1, asset::UvSet::Uv1, identity),
            map(0, asset::UvSet::Uv0, identity),
        ),
        coated(
            1e-3,
            map(1, asset::UvSet::Uv1, identity),
            map(0, asset::UvSet::Uv0, identity),
        ),
    ];
    let conformant = [1., 0., 0., 1.];
    let none = [0.; 4];
    model.meshes = vec![
        // The reference: the normal map on the base coordinates.
        mapped_square(-3.6, 0, none, base, base),
        // On the second set through a transform, the first set mirrored.
        mapped_square(-2.4, 1, none, mirrored, base),
        mapped_square(-1.2, 2, none, through(slanted), base),
        // A bump map through a transform.
        mapped_square(0., 3, none, base, base),
        mapped_square(1.2, 4, none, through(bumped), base),
        // The authored frame through a rotation.
        mapped_square(2.4, 5, conformant, base, base),
        mapped_square(
            3.6,
            6,
            [rotation_cos, -rotation_sin, 0., 1.],
            through(turned),
            base,
        ),
        // The coat on the second set, a quarter turn of the first.
        mapped_square(4.8, 7, conformant, base, quarter),
        mapped_square(6., 8, none, quarter, quarter),
        mapped_square(7.2, 9, conformant, base, quarter),
    ];
    model.images = vec![
        // A tilted normal: [204, 153, 230] decodes to (0.6, 0.2, 0.8).
        asset::Image::Rgba8(image::RgbaImage::from_pixel(
            2,
            2,
            image::Rgba([204, 153, 230, 255]),
        )),
        // A height ramp along both axes, so the bump has a slope that
        // turns with its coordinates.
        asset::Image::Rgba8(image::RgbaImage::from_fn(16, 16, |x, y| {
            let height = (10 * x + 5 * y) as u8;
            image::Rgba([height, height, height, 255])
        })),
    ];
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, model);
    let mut renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
    let input = FrameInput::new(square_camera());
    let observation = r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
// The hit's normal, or its coat's.
fn observed(x:f32,coat:bool)->vec3<f32> {
 let origin=vec3(x,0.1,3.);
 let direction=vec3(0.,0.,-1.);
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,10.)),SCENE_SIDES_AS_RASTER);
 let hit=scene_decode_hit(raw,origin,direction);
 if !hit.hit {
  return vec3(100.);
 }
 let m=scene_material(hit.material_word);
 if coat {
  return ray_coat_normal(hit,m,RayCone(0.,1.));
 }
 return ray_normal(hit,m,RayCone(0.,1.));
}
// The squares' centres, in their order, the last three's coats observed;
// one call site, so the compiler keeps one copy of the hit's shading.
const SQUARES:u32=10u;
const CENTRES=array<f32,10>(-3.6,-2.4,-1.2,0.,1.2,2.4,3.6,4.8,6.,7.2);
@compute @workgroup_size(1) fn observe() {
 var n:array<vec3<f32>,10>;
 for (var square=0u;square<SQUARES;square++) {
  n[square]=observed(CENTRES[square],square>=7u);
 }
 output[0]=vec4(distance(n[1],n[2]),distance(n[3],n[4]),max(distance(n[5],n[6]),distance(n[7],n[8])),min(min(distance(n[1],n[0]),distance(n[3],n[0])),min(distance(n[5],n[0]),distance(n[8],n[9]))));
}
"#;
    let [second, bump, authored, distinct] = observe(
        gpu.0,
        gpu.1,
        &mut renderer,
        &mut scene,
        &input,
        &Settings::default(),
        observation,
    );
    assert!(
        second < 1e-3 && bump < 1e-3 && authored < 1e-3,
        "normals differ from their baked coordinates' by {second} (second set), {bump} (bump), {authored} (authored frame or coat)"
    );
    assert!(
        distinct > 0.1,
        "a transformed map shades as the reference within {distinct}"
    );
}
