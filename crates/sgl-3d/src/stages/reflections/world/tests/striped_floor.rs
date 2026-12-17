//! A nearest-sampled floor maps one texel to one pixel. Every 2×2 block
//! must reflect the red room in exactly its two glossy pixels. A one-pixel
//! pan swaps them with the grout, even as the tracing jitter changes.
use super::*;

#[test]
fn portable_glossy_columns_keep_their_reflection() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let basic = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    check(basic, false);
    if let Some(gpu) = test_support::device() {
        check(gpu, false);
    }
}

#[test]
fn hardware_glossy_columns_keep_their_reflection() {
    for basic in [true, false] {
        if let Some(gpu) = test_support::ray_tracing_device(|limits| {
            if basic {
                wgpu::Limits::default().using_acceleration_structure_values(limits)
            } else {
                limits
            }
        }) {
            check(gpu, true);
        }
    }
}

fn check((device, queue): (wgpu::Device, wgpu::Queue), hardware: bool) {
    use crate::asset::{Image, MaterialTexture, TextureFilter};
    let gpu = (&device, &queue);
    let mut settings = mirror_settings(All);
    settings.antialiasing = settings::Antialiasing::Taa;
    settings.hardware_ray_tracing = hardware;
    settings.diagnostics.ray_tracing = true;
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut scene = Scene::new(&device, &queue);
    let mut floor = plane([-8., 8.], [-8., 8.], 0., 1., 1., 1.);
    for vertex in &mut floor.meshes[0].vertices {
        let [x, _, z] = vertex.position;
        vertex.uv = [0.5 + 0.5 * x, 0.5 + 0.5 * z];
    }
    let mut map = MaterialTexture::new(0);
    map.sampler.mag_filter = TextureFilter::Nearest;
    map.sampler.min_filter = TextureFilter::Nearest;
    map.sampler.mipmap_filter = None;
    floor.materials[0].mr_texture = Some(map);
    floor
        .images
        .push(Image::Rgba8(image::RgbaImage::from_fn(64, 64, |x, _| {
            image::Rgba([0, if x % 2 == 0 { 25 } else { 255 }, 255, 255])
        })));
    let (_, mirror) = test_support::add_static(&device, &queue, &mut scene, floor);
    let mut room = wall();
    room.materials[0].base = [1., 0., 0., 1.];
    for vertex in &mut room.meshes[0].vertices {
        vertex.position = (Vec3::from(vertex.position) * 16.).to_array();
    }
    let (_, room) = test_support::add_static(&device, &queue, &mut scene, room);
    let camera = |pan: usize| {
        let eye = Vec3::new(pan as f32 / 32., 2., 0.);
        Camera {
            eye,
            view: glam::camera::rh::view::look_at_mat4(eye, eye - Vec3::Y, -Vec3::Z),
            projection: crate::perspective(2. * 0.5f32.atan(), 1., 0.1),
        }
    };
    let mut input = FrameInput::new(camera(0));
    input.backdrop = Backdrop::Color([0.; 3]);
    input.hemisphere_light.intensity = 0.;
    input.reflection_environment.intensity = 0.;
    let mut frame = MirrorScene {
        scene,
        mirror,
        input,
    };
    for tick in 0usize..12 {
        let pan = tick.saturating_sub(3);
        frame.input.camera = camera(pan);
        if tick == 8 {
            frame.scene.remove_instance(room).unwrap();
        }
        render_mirror(gpu, &mut renderer, &mut frame, &settings, SIZE);
        let label = format!(
            "{:?}, hardware {hardware}, tick {tick}",
            renderer.binding_tier()
        );
        let world = renderer.world_reflections().unwrap();
        let (raw, _) = world.test_radiance();
        let read =
            |view: &wgpu::TextureView| test_support::read(&device, &queue, view.texture(), 8);
        // Even a rough ray could hit the room. At these angles a unit
        // roughness GGX lobe has density below 1, unlike the glossy
        // samples over the central 90% of the sampling disk.
        for (i, ray) in read(world.test_direction_pdf()).chunks_exact(8).enumerate() {
            assert!(
                test_support::half(&ray[6..]) > 1.,
                "{label}, non-glossy ray {i}"
            );
        }
        for (i, ray) in read(raw).chunks_exact(8).enumerate() {
            let red = test_support::half(ray);
            let expected = if tick < 8 { 1. } else { 0. };
            assert!((red - expected).abs() < 0.01, "{label}, ray {i} red {red}");
        }
        for (i, red) in composite(&device, &queue, &renderer)
            .into_iter()
            .enumerate()
        {
            let glossy = (i + pan).is_multiple_of(2);
            let expected = if tick < 8 && glossy { 1. } else { 0. };
            assert!(
                (red - expected).abs() < 0.01,
                "{label}, pixel {i} red {red}"
            );
        }
        let work = renderer.take_ray_reports(&device)[0]
            .world_reflections
            .unwrap();
        assert_eq!(work.rays, 1024, "{label}, {work:?}");
        assert_eq!(work.hardware_queries > 0, hardware, "{label}, {work:?}");
        assert_eq!(work.portable_queries > 0, !hardware, "{label}, {work:?}");
    }
}
