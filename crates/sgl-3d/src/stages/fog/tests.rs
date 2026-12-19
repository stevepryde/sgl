//! The volumetric fog in real frames: a medium without density leaves the
//! frame as no fog does; a point light's scattering along a froxel column
//! matches a numerical single-scattering integral along its view ray; a
//! shadowed light, local or directional, scatters nothing in the medium its
//! occluder hides from it; the filter blurs each slice by Godot's Gaussian
//! while the history stays unfiltered; a light's fog energy scales its
//! light in the medium and nowhere else; fog volumes add their medium to
//! every froxel they reach; the sky takes its sky affect of the fog; and a
//! light's shadow opacity blends its shadow toward unshadowed on surfaces
//! and in the medium alike; the frame's medium begins `Fog::start` from
//! the eye while fog volumes nearer still fog; and nearer than the first
//! aerial slice the air fades as the aerial volume's does.
use super::froxels;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, FogQuality, Settings};
use crate::shading::gbuffer;
use crate::{
    Backdrop, Camera, DirectionalLight, DirectionalShadow, Fog, FrameInput, HemisphereLight,
    InstanceState, Light, LightShape, Mobility, Scene, test_support,
};
use glam::{Mat4, Quat, Vec2, Vec3};

mod bounds;

const SIZE: [u32; 2] = [160, 90];
const QUALITY: FogQuality = FogQuality::High;

fn projection() -> Mat4 {
    crate::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, 0.1)
}

fn settings(atmosphere: bool) -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere,
        fog_quality: QUALITY,
        ..Settings::default()
    }
}

/// A camera at the origin looking down -Z over a black backdrop, its
/// atmosphere on so that the settings decide whether the fog runs.
fn input(fog: Fog) -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: projection(),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.atmosphere = true;
    input.fog = fog;
    input
}

// In frame zero the first two Halton depths are 1/5 and 2/5 of
// a slice. Put a plane of dense fog at 3/10. Every column in that
// slice must switch from empty to full, regardless of raster jitter.
// Reading extinction before integration distinguishes that switch
// from a moving image edge, a centred sample or a temporal blend.
#[test]
fn capture_jitters_across_a_fog_boundary_without_history() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let depth = QUALITY.volume().1;
    let slice = depth / 2;
    // Two metres per slice here place both sites outside the 0.1 m
    // cull fade at the volume boundary.
    let length = 128.;
    let plane = length * ((slice as f32 + 0.3) / depth as f32).powi(2);
    scene
        .update_fog_volumes(
            &device,
            &queue,
            &[crate::FogVolume {
                center: Vec3::new(0., 0., -plane - 4.),
                size: Vec3::new(128., 128., 8.),
                density: 0.5,
                edge_fade: 0.,
                ..Default::default()
            }],
        )
        .unwrap();
    let output = crate::view::targets::target(&device, "capture fog", SIZE, gbuffer::COLOR);
    let mut session = crate::CaptureSession::new(
        &device,
        &queue,
        scene,
        gbuffer::COLOR,
        SIZE,
        &settings(true),
    )
    .unwrap();
    let request = crate::CaptureRequest::still(0, 0., 2.try_into().unwrap());
    for (last, expected) in [(0, 0.), (1, 0.5)] {
        let result = pollster::block_on(session.capture(request, &output, None, |_, sample| {
            if sample.index > last {
                return Err(());
            }
            Ok(input(Fog {
                length,
                ..Default::default()
            }))
        }));
        assert_eq!(result.is_ok(), last == 1);
        let volume = session.test_froxels();
        let size = volume.texture().size();
        let area = (size.width * size.height) as usize;
        let start = slice as usize * area;
        let bytes = read(&device, &queue, volume);
        for froxel in bytes[start * 8..(start + area) * 8].chunks_exact(8) {
            assert_eq!(test_support::half(&froxel[6..]), expected, "sample {last}");
        }
    }
}

// A whole depth ramp inside one integration step. Clamped linear
// interpolation between two texels gives black over the first quarter,
// white over the last and a mean of 1/2. Raster jitter cannot move the
// central ray off this slab. A midpoint lookup gives 1/2 on every draw.
#[test]
fn capture_samples_a_depth_ramp_inside_a_clipped_field_step() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth ramp"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 2,
        },
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        sample_count: 1,
        mip_level_count: 1,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &[255, 0, 0, 0, 0, 0, 0, 0],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        texture.size(),
    );
    let mut field = crate::FogField::new(
        scene
            .add_shader_resource(crate::ShaderResource::Texture3d(texture))
            .unwrap(),
    );
    field.volume.center.z = -4.;
    field.volume.size = Vec3::new(4., 4., 0.1);
    field.emission = [10.; 3];
    scene.update_fog_fields(&[field]).unwrap();
    let output = crate::view::targets::target(&device, "capture field", SIZE, gbuffer::COLOR);
    let mut session = crate::CaptureSession::new(
        &device,
        &queue,
        scene,
        gbuffer::COLOR,
        SIZE,
        &settings(true),
    )
    .unwrap();
    let mut mean = |count: u16| {
        let request = crate::CaptureRequest::still(0, 0., count.try_into().unwrap());
        let frame = pollster::block_on(session.capture(request, &output, None, |_, _| {
            Ok::<_, ()>(input(Fog {
                length: 16.,
                ..Default::default()
            }))
        }))
        .unwrap()
        .read_hdr()
        .unwrap();
        frame.rgb[((SIZE[1] / 2) * SIZE[0] + SIZE[0] / 2) as usize][0]
    };
    // V-9 starts at 1/5 and 2/5 of the clipped interval. The latter
    // samples 30% white. The next two sites are their mirror images,
    // so those four samples integrate the symmetric ramp exactly.
    near_capture(mean(1), 0., 0.001);
    near_capture(mean(2), 0.15, 0.003);
    near_capture(mean(4), 0.5, 0.003);
}

fn near_capture(value: f32, expected: f32, tolerance: f32) {
    assert!(
        (value - expected).abs() < tolerance,
        "{value} vs {expected}"
    );
}

/// `frames` frames of `scene` seen as `input`, the first a camera cut.
fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
    frames: usize,
) -> TestRenderer {
    let mut renderer = TestRenderer::for_test(device, queue, SIZE, settings);
    let output = crate::view::targets::target(device, "fog frames", SIZE, gbuffer::COLOR);
    for frame in 0..frames {
        let mut input = *input;
        input.camera_cut = frame == 0;
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            device,
            queue,
            &mut encoder,
            scene,
            &input,
            settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
    }
    renderer
}

// Defect: reprojecting a volume written with a different Fog::length reads
// density from another world position, as Godot's lookup through the
// current length does. The frame after the change reprojects its
// predecessor (V-3), so the independent oracle is a fixed box at 4..6 m:
// its interior keeps its authored density and empty space stays empty when
// only the covered range grows or shrinks. Shader validation cannot detect
// a valid lookup into the wrong historical grid.
#[test]
fn changing_fog_range_keeps_a_stationary_volume_in_place() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    for filter in [false, true] {
        for (before, after) in [(10., 20.), (20., 10.)] {
            let mut scene = Scene::new(&device, &queue);
            scene
                .update_fog_volumes(
                    &device,
                    &queue,
                    &[crate::FogVolume {
                        center: Vec3::new(0., 0., -5.),
                        size: Vec3::new(20., 20., 2.),
                        density: 0.1,
                        edge_fade: 0.,
                        ..Default::default()
                    }],
                )
                .unwrap();
            let mut choice = settings(true);
            choice.fog_filter = filter;
            let mut frame = input(Fog {
                length: before,
                ..Default::default()
            });
            let mut renderer = render(&device, &queue, &mut scene, &frame, &choice, 2);
            let output =
                crate::view::targets::target(&device, "fog range change", SIZE, gbuffer::COLOR);
            frame.fog.length = after;
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &frame,
                &choice,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
            let view = renderer.fog_volumes()[0];
            let extent = view.texture().size();
            let density = texels(&read(&device, &queue, view));
            let size = [extent.width, extent.height, extent.depth_or_array_layers];
            let mut interior = 0;
            let mut empty = 0;
            for z in 0..size[2] {
                let depth = -froxel_center(&frame, size, [size[0] / 2, size[1] / 2, z]).z;
                let index = (z * size[0] * size[1] + size[1] / 2 * size[0] + size[0] / 2) as usize;
                let actual = density[index][3];
                if (4.5..5.5).contains(&depth) {
                    interior += 1;
                    assert!(
                        (actual - 0.1).abs() < 1e-4,
                        "{before}->{after}, filter {filter}, depth {depth}: box density {actual}"
                    );
                } else if (2.0..3.0).contains(&depth) || (9.0..11.0).contains(&depth) {
                    empty += 1;
                    assert!(
                        actual < 1e-4,
                        "{before}->{after}, filter {filter}, depth {depth}: density {actual} outside the box"
                    );
                }
            }
            assert!(
                interior > 0 && empty > 0,
                "fixture must sample the box and empty space"
            );
        }
    }
}

// Defect (O-7): a Fog::length that differs at all from the last frame's
// drops the froxels' history and jitter, so a game that computes its length
// each frame with rounding noise never accumulates: every froxel shows its
// centre's single sample. The oracle is equivalence: a length one f32 step
// apart on alternate frames moves no froxel by more than a millionth of its
// depth, so its volume must converge as the unchanged length's does. A box
// whose near face at 5 m crosses a slice, faded over Godot's 0.1 m, makes the
// froxels there differ between their centre's sample and the mean of their
// jittered ones. The bound is the half-float store: each frame's froxel is
// stored to within a step (HALF_STEP relative) and keeps 0.9 of the last,
// so two runs whose inputs agree differ by at most the steps a 0.9 history
// sums, 10 steps of the largest density.
#[test]
fn a_length_with_rounding_noise_accumulates_as_an_unchanged_one() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const HALF_STEP: f32 = 1. / 1024.;
    const DENSITY: f32 = 0.1;
    const LENGTH: f32 = 20.;
    let settings = settings(true);
    // The froxels' extinction after 48 frames, three jitter cycles, with the
    // length on odd frames `odd`.
    let run = |odd: f32| {
        let mut scene = Scene::new(&device, &queue);
        scene
            .update_fog_volumes(
                &device,
                &queue,
                &[crate::FogVolume {
                    center: Vec3::new(0., 0., -6.),
                    size: Vec3::new(40., 40., 2.),
                    density: DENSITY,
                    edge_fade: 0.,
                    ..Default::default()
                }],
            )
            .unwrap();
        let mut frame = input(Fog {
            length: LENGTH,
            ..Default::default()
        });
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let output =
            crate::view::targets::target(&device, "fog length noise", SIZE, gbuffer::COLOR);
        for index in 0..48 {
            frame.camera_cut = index == 0;
            frame.fog.length = if index % 2 == 1 { odd } else { LENGTH };
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &frame,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
        }
        let view = renderer.fog_volumes()[0];
        texels(&read(&device, &queue, view))
            .into_iter()
            .map(|texel| texel[3])
            .collect::<Vec<_>>()
    };
    let steady = run(LENGTH);
    let noisy = run(LENGTH.next_up());
    let partial = steady
        .iter()
        .filter(|&&d| d > 0.05 * DENSITY && d < 0.95 * DENSITY)
        .count();
    assert!(
        partial > 0,
        "the box's face must leave froxels partly inside it"
    );
    let bound = 10. * HALF_STEP * DENSITY;
    let (worst, at) = steady
        .iter()
        .zip(&noisy)
        .map(|(a, b)| (a - b).abs())
        .enumerate()
        .fold(
            (0f32, 0),
            |(worst, at), (i, d)| {
                if d > worst { (d, i) } else { (worst, at) }
            },
        );
    assert!(
        worst <= bound,
        "a length alternating by one f32 step left froxel {at} at {} where the unchanged length's is {} ({worst} apart, bound {bound}; {partial} froxels partly in the box)",
        noisy[at],
        steady[at]
    );
}

fn texels(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .chunks_exact(8)
        .map(|texel| std::array::from_fn(|channel| test_support::half(&texel[channel * 2..])))
        .collect()
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView) -> Vec<u8> {
    test_support::read(device, queue, view.texture(), 8)
}

/// A static occluder: `test_support::cube` scaled by `scale` about `center`.
fn add_box(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    center: Vec3,
    scale: Vec3,
) {
    let ids = scene
        .add_asset(device, queue, test_support::cube())
        .unwrap();
    scene
        .add_instance(
            device,
            queue,
            InstanceState {
                model: ids.model,
                pose: Mat4::from_translation(center) * Mat4::from_scale(scale),
                visible: true,
                capture_visible: true,
            },
            Mobility::Static,
        )
        .unwrap();
}

/// The world position of froxel `index` of a volume of `size` seen by
/// `input`'s camera at the origin, without jitter: the centre of its
/// column at the centre of its slice.
fn froxel_center(input: &FrameInput, size: [u32; 3], index: [u32; 3]) -> Vec3 {
    let (ndc, depth) = froxel_ray(input, size, [index[0], index[1]], index[2]);
    view_ray(input, ndc) * depth
}

/// Column `column`'s frame position and slice `slice`'s view depth, from
/// the frame's geometry: columns split the frame evenly, and slices split
/// the fog's length as the volume's detail spread spaces them.
fn froxel_ray(input: &FrameInput, size: [u32; 3], column: [u32; 2], slice: u32) -> (Vec2, f32) {
    let u = (column[0] as f32 + 0.5) / size[0] as f32;
    let v = (column[1] as f32 + 0.5) / size[1] as f32;
    let unit = (slice as f32 + 0.5) / size[2] as f32;
    let depth = input.fog.length * unit * unit;
    (Vec2::new(u * 2. - 1., 1. - v * 2.), depth)
}

/// The view-space point a metre deep under frame position `ndc`, which the
/// camera's projection maps there.
fn view_ray(input: &FrameInput, ndc: Vec2) -> Vec3 {
    let p = input.camera.projection;
    Vec3::new(
        (ndc.x + p.z_axis.x) / p.x_axis.x,
        (ndc.y + p.z_axis.y) / p.y_axis.y,
        -1.,
    )
}

// Defect: the volume's split leaves its froxels far from square, or a side
// past the device's 3D texture limit as the frame narrows (at 60×1900 High
// asked for 2090 froxels tall, past WebGPU's default 2048), so creating the
// volume fails. The oracle is the documented sizing: a frame and its
// transpose take transposed volumes, each froxel covers as many pixels
// across as down up to truncating its counts, and no side leaves
// 1..=limit.
#[test]
fn froxels_stay_square_and_within_the_texture_limit_however_thin_the_frame() {
    const LIMIT: u32 = 2048;
    for quality in [FogQuality::Low, FogQuality::High] {
        for render in [[60, 1900], [1900, 60], [40, 1300], [1920, 1080], [7, 7]] {
            let [x, y, _] = froxels(quality, render, LIMIT);
            let [across, down, _] = froxels(quality, [render[1], render[0]], LIMIT);
            assert_eq!([x, y], [down, across], "{quality:?} {render:?} transposed");
            let aspect = (render[0] as f32 / x as f32) / (render[1] as f32 / y as f32);
            let truncation = (x + 1) as f32 / x as f32 * (y + 1) as f32 / y as f32;
            assert!(
                aspect.max(aspect.recip()) <= truncation,
                "{quality:?} {render:?}: {x}×{y} froxels, aspect {aspect}"
            );
        }
        for render in [[1, 1 << 20], [1 << 20, 1]] {
            let [x, y, _] = froxels(quality, render, LIMIT);
            assert!(
                (1..=LIMIT).contains(&x) && (1..=LIMIT).contains(&y),
                "{quality:?} {render:?}: {x}×{y} froxels"
            );
        }
    }
}

// Defect: the fog adds light or dims where the medium has no density, or
// the composition is not color * transmittance + scattering, so the frame
// with an empty medium, skipped or run, differs from the frame with no fog.
// The run's integrated volume must be exactly clear, and a denser medium
// must change the frame.
#[test]
fn an_empty_medium_leaves_the_frame_as_no_fog_does() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    add_box(
        &device,
        &queue,
        &mut scene,
        Vec3::new(0., -0.5, -6.),
        Vec3::new(3., 1., 3.),
    );
    // All of the hemisphere fill's ambient light, so the ambient's
    // scattering is among what an empty medium must not add.
    let mut frame = input(Fog {
        density: 0.,
        length: 30.,
        anisotropy: 0.5,
        ambient: 1.,
        ..Fog::default()
    });
    frame.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(0.3, -1., -0.4),
        color: [1., 0.9, 0.8],
        illuminance: 4.,
        shadow: Some(DirectionalShadow {
            distance: 30.,
            cascades: 2,
        }),
        ..Default::default()
    });
    frame.hemisphere_light = HemisphereLight {
        sky_color: [0.4, 0.5, 0.7],
        ground_color: [0.1, 0.1, 0.1],
        intensity: 1.,
    };
    frame.backdrop = Backdrop::Color([0.2, 0.3, 0.45]);
    let composite = |renderer: &TestRenderer| read(&device, &queue, &renderer.targets().composite);
    let unfogged = composite(&render(
        &device,
        &queue,
        &mut scene,
        &frame,
        &settings(false),
        1,
    ));
    // Without a medium the fog has nothing to do.
    let skipped = composite(&render(
        &device,
        &queue,
        &mut scene,
        &frame,
        &settings(true),
        1,
    ));
    assert!(skipped == unfogged, "no medium changed the frame");
    // An empty fog volume runs the fog over a medium without density; the
    // second frame reprojects the first's volume.
    scene
        .update_fog_volumes(
            &device,
            &queue,
            &[crate::FogVolume {
                center: Vec3::new(0., 0., -6.),
                rotation: glam::Quat::IDENTITY,
                size: Vec3::splat(4.),
                density: 0.,
                albedo: [1.; 3],
                edge_fade: 0.,
            }],
        )
        .unwrap();
    let empty = render(&device, &queue, &mut scene, &frame, &settings(true), 2);
    let integrated = texels(&read(&device, &queue, empty.fog_volumes()[2]));
    assert!(
        integrated.iter().all(|texel| *texel == [0., 0., 0., 1.]),
        "an empty medium scattered or dimmed"
    );
    assert!(
        composite(&empty) == unfogged,
        "an empty medium changed the frame"
    );
    frame.fog.density = 0.05;
    let dense = composite(&render(
        &device,
        &queue,
        &mut scene,
        &frame,
        &settings(true),
        1,
    ));
    assert!(dense != unfogged, "a dense medium left the frame unfogged");
}

/// Henyey-Greenstein's phase function.
fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    (1. - g * g) / (4. * std::f32::consts::PI * (1. + g * g - 2. * g * cos_theta).powf(1.5))
}

// Defect: the injection's units, phase, light attenuation or albedo, or the
// integration's step or extinction, are wrong. The
// reference integrates single scattering along each column's view ray from
// the camera to a slice's centre by brute force: a homogeneous medium's
// transmittance exp(-sigma t) (Beer-Lambert) times what it scatters from a
// point light of known intensity, inverse-square falloff and range window
// (the light's documented attenuation), weighted by the phase function.
#[test]
fn point_light_scattering_matches_a_single_scattering_integral() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let light_position = Vec3::new(1.2, 1.2, -4.5);
    let intensity = 40.;
    let range = 25.;
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: light_position,
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                color: [1.; 3],
                intensity,
                range,
                specular: 1.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let fog = Fog {
        density: 0.06,
        albedo: [1., 0.5, 0.25],
        anisotropy: 0.4,
        length: 10.,
        ..Fog::default()
    };
    let frame = input(fog);
    let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    let integrated = texels(&read(&device, &queue, renderer.fog_volumes()[2]));
    let mut checked = 0;
    for column in [
        [size[0] / 2, size[1] / 2],
        [size[0] * 3 / 4, size[1] / 2],
        [size[0] / 3, size[1] / 3],
        [size[0] * 2 / 3, size[1] * 2 / 3],
    ] {
        let along = view_ray(&frame, froxel_ray(&frame, size, column, 0).0);
        let direction = along.normalize();
        // Close passes concentrate the light into a few slices, where the
        // froxels' resolution, not the method, limits agreement.
        let closest = (light_position - direction * light_position.dot(direction)).length();
        assert!(
            closest > 1.,
            "column {column:?} passes {closest} m from the light"
        );
        for slice in [size[2] / 4, size[2] / 2, size[2] * 3 / 4, size[2] - 1] {
            let distance = froxel_ray(&frame, size, column, slice).1 * along.length();
            let steps = 20_000;
            let step = distance / steps as f32;
            let mut reference = [0f32; 3];
            for index in 0..steps {
                let t = (index as f32 + 0.5) * step;
                let point = direction * t;
                let to_light = light_position - point;
                let square = to_light.length_squared();
                let window = (1. - (square / (range * range)).powi(2))
                    .clamp(0., 1.)
                    .powi(2);
                let irradiance = intensity * window / square.max(1e-4);
                let phase = henyey_greenstein(direction.dot(to_light.normalize()), fog.anisotropy);
                let attenuated = irradiance * phase * (-fog.density * t).exp() * step;
                for (sum, albedo) in reference.iter_mut().zip(fog.albedo) {
                    *sum += fog.density * albedo * attenuated;
                }
            }
            let texel = integrated[((slice * size[1] + column[1]) * size[0] + column[0]) as usize];
            for channel in 0..3 {
                let error = (texel[channel] - reference[channel]).abs();
                assert!(
                    error <= 0.03 * reference[channel] + 1e-4,
                    "column {column:?} slice {slice} channel {channel}: {} against the integral's {}",
                    texel[channel],
                    reference[channel]
                );
            }
            let transmittance = (-fog.density * distance).exp();
            assert!(
                (texel[3] - transmittance).abs() <= 2e-3,
                "column {column:?} slice {slice}: transmittance {} against Beer-Lambert's {transmittance}",
                texel[3]
            );
            checked += usize::from(reference[0] > 1e-3);
        }
    }
    assert!(
        checked >= 8,
        "too few samples carry measurable light: {checked}"
    );
}

// Defect: one jittered sample per froxel of a point light's inverse square
// spikes to thousands of times the froxel's light whenever it lands
// centimetres from the light, and the reprojected history holds each spike
// for frames, so the fog about a still light pulses with the 16-frame jitter
// cycle (and a moving light leaves puffs behind it). A still scene's fog
// must hold still: once the history has settled, the froxel holding the
// light changes by at most a quarter over a whole jitter cycle, on the
// view's axis and at the frame's corners, where the frustum shears a froxel
// half a metre across. The bound follows from the froxel's geometry, not from a
// measurement: with the light at the centre of the froxel's bounding box in
// view space, every jittered sample lies within half the box's diagonal b of
// it, so with b² added to the inverse square's denominator, as the medium
// takes it, each sample's 1/(d² + b²) lies between 1/(1.25 b²) and 1/b², a
// quarter apart at most, and so does any history mix of them. Unbiased, 1/d²
// ranges a thousandfold between the samples.
#[test]
fn a_still_point_light_holds_its_froxel_steady_over_the_jitter_cycle() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.05,
        anisotropy: 0.,
        // Slices metres deep a few metres out, as a long fog's are.
        length: 100.,
        ..Fog::default()
    };
    let frame = input(fog);
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    // A froxel's corner at unit coordinates `unit` of the volume, in view
    // space (the camera's view is the identity), from the frame's geometry.
    let corner = |unit: Vec3| {
        let ndc = Vec2::new(unit.x * 2. - 1., 1. - unit.y * 2.);
        view_ray(&frame, ndc) * fog.length * unit.z * unit.z
    };
    // Froxels about 4 m out, their slices 0.6 m deep and their columns about
    // 5 cm across: on the view's axis, and at the frame's top-left and
    // bottom-right corners.
    for column in [
        [size[0] / 2, size[1] / 2],
        [1, 1],
        [size[0] - 2, size[1] - 2],
    ] {
        let index = [column[0], column[1], 12];
        let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for offset in 0..8u32 {
            let unit = Vec3::new(
                (index[0] + (offset & 1)) as f32 / size[0] as f32,
                (index[1] + (offset >> 1 & 1)) as f32 / size[1] as f32,
                (index[2] + (offset >> 2)) as f32 / size[2] as f32,
            );
            let p = corner(unit);
            low = low.min(p);
            high = high.max(p);
        }
        let mut scene = Scene::new(&device, &queue);
        scene
            .add_light(
                &device,
                &queue,
                Light {
                    position: (low + high) * 0.5,
                    shape: LightShape::Point {
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    color: [1.; 3],
                    intensity: 10.,
                    range: 25.,
                    specular: 1.,
                    casts_shadow: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let settings = settings(true);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let output = crate::view::targets::target(&device, "fog frames", SIZE, gbuffer::COLOR);
        let at = ((index[2] * size[1] + index[1]) * size[0] + index[0]) as usize;
        let mut light = Vec::new();
        // Three jitter cycles: two for the history to settle, the third read.
        for frame_index in 0..48 {
            let mut input = frame;
            input.camera_cut = frame_index == 0;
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
            if frame_index >= 32 {
                light.push(texels(&read(&device, &queue, renderer.fog_volumes()[0]))[at][0]);
            }
        }
        let (least, most) = light
            .iter()
            .fold((f32::MAX, 0f32), |(least, most), &value| {
                (least.min(value), most.max(value))
            });
        assert!(
            least > 1e-3,
            "froxel {index:?}, holding the light, is unlit: {light:?}"
        );
        assert!(
            most <= 1.25 * least,
            "froxel {index:?}, holding a still light, ranged {least} to {most} over a jitter cycle: {light:?}"
        );
    }
}

// Defect: the medium's bias of a light's inverse square depends on where
// the froxel lies on screen, as one oblique corner-to-corner vector of a
// froxel the frustum shears does: such a measure differs between a froxel
// and its mirror image across the view's axis, so a light near the camera
// would hold different fog on either side of the screen. The camera's
// projection is symmetric, so a light and its mirror image each lit in the
// froxel holding it must hold the same light there, at every corner of the
// frame, within the half-float volume's rounding.
#[test]
fn a_light_holds_the_same_fog_on_either_side_of_the_screen() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.05,
        anisotropy: 0.,
        length: 100.,
        ..Fog::default()
    };
    let frame = input(fog);
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    // The light a centimetre toward the camera from the centre of froxel
    // `index`, alone (a light exactly at a sample has no direction and
    // lights nothing there); the froxel's light on the first frame, which
    // samples froxel centres.
    let held = |index: [u32; 3]| {
        let mut scene = Scene::new(&device, &queue);
        scene
            .add_light(
                &device,
                &queue,
                Light {
                    position: {
                        let center = froxel_center(&frame, size, index);
                        center - center.normalize() * 0.01
                    },
                    shape: LightShape::Point {
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    color: [1.; 3],
                    intensity: 10.,
                    range: 25.,
                    specular: 1.,
                    casts_shadow: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
        let at = ((index[2] * size[1] + index[1]) * size[0] + index[0]) as usize;
        texels(&read(&device, &queue, renderer.fog_volumes()[0]))[at][0]
    };
    for (column, slice) in [([1, 1], 12), ([size[0] - 2, 1], 12), ([3, 5], 20)] {
        let index = [column[0], column[1], slice];
        let mirror = [size[0] - 1 - column[0], size[1] - 1 - column[1], slice];
        let (light, mirrored) = (held(index), held(mirror));
        assert!(
            light > 1e-3,
            "froxel {index:?}, holding the light, is unlit"
        );
        assert!(
            (light - mirrored).abs() <= 4e-3 * light,
            "froxel {index:?} holds {light} of a light at its centre, its mirror image {mirror:?} {mirrored}"
        );
    }
}

// Defect: the medium's bias of a light's inverse square reaches froxels far
// smaller than their distance to the light, dimming a distant light's fog.
// There the bias is the froxel's squared diagonal over thousands of square
// metres, under a thousandth, so each froxel's first-frame light (its centre,
// unjittered) must equal the light's physical falloff at that centre
// (the light's documented attenuation and the phase function), within the
// half-float volume's rounding.
#[test]
fn froxels_far_smaller_than_their_distance_to_a_light_keep_its_falloff() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.05,
        anisotropy: 0.,
        // Slices a few centimetres deep near the camera.
        length: 10.,
        ..Fog::default()
    };
    let frame = input(fog);
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    // Far ahead of and beside the near froxels below: 4 m and more away from
    // froxels at most about 3 cm across.
    let light_position = Vec3::new(1.5, 0.5, -5.5);
    let intensity = 40.;
    let range = 25.;
    let mut scene = Scene::new(&device, &queue);
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: light_position,
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                color: [1.; 3],
                intensity,
                range,
                specular: 1.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
    let written = texels(&read(&device, &queue, renderer.fog_volumes()[0]));
    let mut checked = 0;
    for slice in [8, 12, 16] {
        for column in [
            [size[0] / 2, size[1] / 2],
            [size[0] / 4, size[1] / 3],
            [size[0] * 3 / 4, size[1] * 2 / 3],
        ] {
            let index = [column[0], column[1], slice];
            let center = froxel_center(&frame, size, index);
            let square = (light_position - center).length_squared();
            let window = (1. - (square / (range * range)).powi(2))
                .clamp(0., 1.)
                .powi(2);
            let expected =
                fog.density * intensity * window / square * henyey_greenstein(0., fog.anisotropy);
            let texel = written[((slice * size[1] + column[1]) * size[0] + column[0]) as usize][0];
            assert!(
                (texel - expected).abs() <= 2e-3 * expected,
                "froxel {index:?}, {} m from the light: {texel} against its falloff's {expected}",
                square.sqrt()
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 9);
}

/// Godot's filter weights (b130438 `volumetric_fog_process.glsl`
/// MODE_FILTER `gauss`), from three froxels before to three after.
const GODOT_GAUSS: [f32; 7] = [
    0.071303, 0.131514, 0.189879, 0.214607, 0.189879, 0.131514, 0.071303,
];

/// `volume` of `size` blurred along `axis` (0 x, 1 y) by Godot's weights,
/// its coordinates clamped to the volume as Godot clamps them.
fn godot_gaussian(volume: &[[f32; 4]], size: [u32; 3], axis: usize) -> Vec<[f32; 4]> {
    let index = |at: [u32; 3]| ((at[2] * size[1] + at[1]) * size[0] + at[0]) as usize;
    let mut blurred = vec![[0.; 4]; volume.len()];
    for z in 0..size[2] {
        for y in 0..size[1] {
            for x in 0..size[0] {
                let at = [x, y, z];
                let sum = &mut blurred[index(at)];
                for (tap, weight) in GODOT_GAUSS.iter().enumerate() {
                    let mut from = at;
                    from[axis] =
                        (at[axis] as i32 + tap as i32 - 3).clamp(0, size[axis] as i32 - 1) as u32;
                    for (channel, value) in volume[index(from)].iter().enumerate() {
                        sum[channel] += weight * value;
                    }
                }
            }
        }
    }
    blurred
}

// Defect: the filter takes other weights, axes or edges than Godot's, the
// integration reads the unfiltered froxels, or the filter reaches the history
// the next frame reprojects, which Godot copies before it filters, or it
// leaves a channel out. Over two frames of a point light in a medium whose
// density falls with height, so its light and its extinction both vary
// across the frame, the froxels the frame wrote are the same with the filter
// as without, the froxels it integrates are Godot's Gaussian of them along x
// and then y within half-float rounding, and the integrated volume differs
// from the unfiltered one.
#[test]
fn the_filter_blurs_each_slice_by_godots_gaussian_and_leaves_the_history_unfiltered() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0.5, 0.3, -3.),
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                color: [1.; 3],
                intensity: 40.,
                range: 25.,
                specular: 1.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let frame = input(Fog {
        density: 0.06,
        height: -1.,
        height_falloff: 3.,
        length: 10.,
        ..Fog::default()
    });
    let mut volumes = |fog_filter: bool| {
        let settings = Settings {
            fog_filter,
            ..settings(true)
        };
        let renderer = render(&device, &queue, &mut scene, &frame, &settings, 2);
        renderer
            .fog_volumes()
            .map(|view| texels(&read(&device, &queue, view)))
    };
    let [written, filtered, integrated] = volumes(true);
    let [unfiltered_written, _, unfiltered_integrated] = volumes(false);
    assert!(
        written == unfiltered_written,
        "the filter changed the froxels the next frame reprojects"
    );
    assert!(
        integrated != unfiltered_integrated,
        "the integration ignored the filter"
    );
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    let expected = godot_gaussian(&godot_gaussian(&written, size, 0), size, 1);
    // Two half-float roundings of non-negative sums, one per pass.
    let tolerance = |expected: f32| 2e-3 * expected + 1e-6;
    // Froxels the filter moved by far more than that, in the light (red) and
    // the extinction, where a wrong kernel would show.
    let mut spread = [0; 2];
    for (index, ((filtered, expected), written)) in
        filtered.iter().zip(&expected).zip(&written).enumerate()
    {
        for channel in 0..4 {
            assert!(
                (filtered[channel] - expected[channel]).abs() <= tolerance(expected[channel]),
                "froxel {index} channel {channel}: {} against Godot's Gaussian {}",
                filtered[channel],
                expected[channel]
            );
        }
        for (moved, channel) in spread.iter_mut().zip([0, 3]) {
            *moved += usize::from(
                (expected[channel] - written[channel]).abs() > 10. * tolerance(expected[channel]),
            );
        }
    }
    assert!(
        spread.iter().all(|moved| *moved > 10_000),
        "the filter moved only {spread:?} froxels' light and extinction"
    );
}

// Defect: the injection ignores a light's shadow, or samples it where the
// medium is not, so light leaks into the medium beneath an opaque slab.
// The occluder's geometry decides: froxels well below the slab, within the
// light's reach, see none of a local light and, through Godot's fog tap,
// at most exp(-10 x the metres they lie behind the slab's top) of the
// directional light; froxels above it see it.
#[test]
fn shadowed_lights_scatter_almost_nothing_behind_their_occluder() {
    slab_shadows(&[
        ("local atlas", true, false),
        ("directional cascades", false, false),
    ]);
}

// Defect: a frame whose shadows are traced in hardware, which draws the
// cascades for the fog alone (`effective::shadow_maps`), leaving them
// undrawn although the medium takes the directional light, so the medium
// under the slab is lit. The same geometry decides.
#[test]
fn the_medium_takes_the_cascades_beside_traced_shadows() {
    slab_shadows(&[("directional cascades beside traced shadows", false, true)]);
}

/// Each case's light (the local spot, else the directional light; with
/// shadows traced in hardware where asked and the adapter can) scatters
/// above an opaque slab and not beneath it.
fn slab_shadows(cases: &[(&str, bool, bool)]) {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.1,
        anisotropy: 0.,
        length: 20.,
        ..Fog::default()
    };
    // The slab spans y 1.4..1.6, x ±20 and z -27.5..-7.5: it begins 7.5 m
    // ahead, so the camera sees the medium under it and, over its near
    // edge, the medium above it.
    let slab = |device: &wgpu::Device, queue: &wgpu::Queue| {
        let mut scene = Scene::new(device, queue);
        add_box(
            device,
            queue,
            &mut scene,
            Vec3::new(0., 1.5, -17.5),
            Vec3::new(40., 0.2, 20.),
        );
        scene
    };
    // Whether the camera sees a point above the slab: its ray clears the
    // near edge's top (y 1.6 at 7.5 m), by an eighth. The fog lights only
    // the medium a pixel can read (D-179), so a froxel the slab hides from
    // the camera holds nothing, whatever lights it.
    let seen_above = |point: Vec3| point.y * 7.5 > 1.8 * -point.z;
    let spot = Vec3::new(0., 4., -10.);
    // Where each light reaches the medium.
    let reached = |local: bool, point: Vec3| {
        if local {
            // Within the spot's inner cone and range.
            let below = spot.y - point.y;
            let across = Vec3::new(point.x - spot.x, 0., point.z - spot.z).length();
            below > 0.5 && across < below * 0.6f32.tan() && (spot - point).length() < 12.
        } else {
            // Beneath the slab, away from its edges along the light.
            point.x.abs() < 15. && point.z < -9. && point.z > -25.
        }
    };
    for &(label, local, traced) in cases {
        let traced_gpu = traced.then(|| test_support::ray_tracing_device(|limits| limits));
        let (device, queue) = match &traced_gpu {
            Some(Some((device, queue))) => (device, queue),
            Some(None) => continue,
            None => (&device, &queue),
        };
        let settings = Settings {
            hardware_ray_tracing: traced,
            ray_traced_shadows: traced,
            ..settings(true)
        };
        let mut scene = slab(device, queue);
        let mut frame = input(fog);
        if local {
            scene
                .add_light(
                    device,
                    queue,
                    Light {
                        position: spot,
                        shape: LightShape::Spot {
                            direction: Vec3::NEG_Y,
                            inner_angle: 0.6,
                            outer_angle: 0.9,
                            radius: LightShape::DEFAULT_RADIUS,
                        },
                        color: [1.; 3],
                        intensity: 100.,
                        range: 15.,
                        specular: 1.,
                        casts_shadow: true,
                        ..Default::default()
                    },
                )
                .unwrap();
        } else {
            frame.directional_lights[0] = Some(DirectionalLight {
                direction: Vec3::new(0.2, -1., 0.1),
                color: [1.; 3],
                illuminance: 5.,
                shadow: Some(DirectionalShadow {
                    distance: 40.,
                    cascades: 2,
                }),
                ..Default::default()
            });
        }
        let renderer = render(device, queue, &mut scene, &frame, &settings, 1);
        let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
        let froxels = texels(&read(device, queue, renderer.fog_volumes()[0]));
        let (mut below, mut above) = (Vec::new(), Vec::new());
        for z in 0..size[2] {
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let point = froxel_center(&frame, size, [x, y, z]);
                    if !reached(local, point) || point.z > -1. {
                        continue;
                    }
                    let [light, _, _, extinction] =
                        froxels[((z * size[1] + y) * size[0] + x) as usize];
                    if point.y < 0.4 {
                        // The camera sees under the slab: the froxel holds
                        // its medium, so its darkness is the shadow's.
                        assert!(extinction > 0.09, "{label}: froxel {x},{y},{z} is unlit");
                        below.push(light);
                    } else if point.y > 2.6 && seen_above(point) {
                        above.push(light);
                    }
                }
            }
        }
        assert!(
            below.len() > 100 && above.len() > 10,
            "{label}: {} froxels below and {} above",
            below.len(),
            above.len()
        );
        let darkest_above = above.iter().copied().fold(f32::MAX, f32::min);
        let brightest_below = below.iter().copied().fold(0., f32::max);
        assert!(darkest_above > 0., "{label}: lit medium scattered nothing");
        // Froxels below y 0.4 lie at least 1.2 m behind the slab's top.
        let most_below = if local {
            0.
        } else {
            darkest_above * (-10f32 * 1.2).exp()
        };
        assert!(
            brightest_below <= most_below,
            "{label}: {brightest_below} scattered beneath the occluder, against {darkest_above} above it"
        );
    }
}

// Defect: a light's fog energy does not scale what it scatters in the
// medium, a light at 0 still scatters there, or the energy reaches its
// surface lighting. The reference is the same light's in-scatter at fog
// energy 1, measured froxel by froxel: at 2 each froxel holds twice it, at
// 0 none, and without fog the frame is the same, and lit, at 0 as at 1.
#[test]
fn fog_energy_scales_a_light_in_the_medium_alone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.05,
        anisotropy: 0.3,
        length: 20.,
        ..Fog::default()
    };
    for (label, local) in [("scene light", true), ("directional light", false)] {
        // Each froxel's in-scatter, and the frame without fog, with the light
        // at `fog_energy` over a floor beneath it.
        let observe = |fog_energy: f32| {
            let mut scene = Scene::new(&device, &queue);
            add_box(
                &device,
                &queue,
                &mut scene,
                Vec3::new(0., -2., -10.),
                Vec3::new(20., 1., 20.),
            );
            let mut frame = input(fog);
            if local {
                scene
                    .add_light(
                        &device,
                        &queue,
                        Light {
                            position: Vec3::new(0., 3., -8.),
                            shape: LightShape::Spot {
                                direction: Vec3::NEG_Y,
                                inner_angle: 0.5,
                                outer_angle: 0.8,
                                radius: LightShape::DEFAULT_RADIUS,
                            },
                            intensity: 60.,
                            range: 12.,
                            casts_shadow: true,
                            fog_energy,
                            ..Light::default()
                        },
                    )
                    .unwrap();
            } else {
                frame.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.2, -1., 0.1),
                    illuminance: 3.,
                    shadow: Some(DirectionalShadow {
                        distance: 30.,
                        cascades: 2,
                    }),
                    fog_energy,
                    ..DirectionalLight::default()
                });
            }
            let fogged = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
            let in_scatter: Vec<[f32; 3]> = texels(&read(&device, &queue, fogged.fog_volumes()[0]))
                .into_iter()
                .map(|froxel| [froxel[0], froxel[1], froxel[2]])
                .collect();
            let unfogged = render(&device, &queue, &mut scene, &frame, &settings(false), 1);
            let surfaces = read(&device, &queue, &unfogged.targets().composite);
            (in_scatter, surfaces)
        };
        let (single, surfaces) = observe(1.);
        let lit = single
            .iter()
            .filter(|froxel| froxel.iter().any(|&channel| channel > 1e-3))
            .count();
        assert!(lit > 100, "{label}: {lit} froxels carry measurable light");
        let (double, _) = observe(2.);
        for (index, (twice, once)) in double.iter().zip(&single).enumerate() {
            for channel in 0..3 {
                let expected = 2. * once[channel];
                assert!(
                    (twice[channel] - expected).abs() <= 1e-3 * expected + 1e-6,
                    "{label}: froxel {index} channel {channel} holds {} at fog energy 2, twice {} is {expected}",
                    twice[channel],
                    once[channel]
                );
            }
        }
        let (none, surfaces_at_zero) = observe(0.);
        assert!(
            none.iter().flatten().all(|&channel| channel == 0.),
            "{label}: the medium scattered light at fog energy 0"
        );
        assert!(
            texels(&surfaces)
                .iter()
                .any(|texel| texel[..3].iter().any(|&channel| channel > 0.)),
            "{label}: the light lit no surface"
        );
        assert!(
            surfaces_at_zero == surfaces,
            "{label}: fog energy 0 changed the surfaces' light"
        );
    }
}

// Defect: a fog volume's box is placed, turned or sized wrongly, or its
// density does not add to the medium's; or its froxel bounds leave out
// froxels it reaches, at its faces or where it crosses the frame's edge,
// the camera's plane or the volume's far end, or holds the camera; or a
// froxel reads another volume's record for bounds that skip culled
// volumes; or the bounds misplace the camera (its position, turn or
// off-centre projection). The boxes' definitions decide: a froxel holds the
// frame's medium plus each box's density where its centre lies, and
// scatters an isotropic, unshadowed directional light by the albedos those
// densities weight, Godot's scattering.
#[test]
fn fog_volumes_add_their_medium_to_every_froxel_they_reach() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    // A camera away from the origin, turned, with an off-centre projection;
    // each box is placed relative to it.
    let turn = Quat::from_rotation_y(0.7);
    let world_from_camera = Mat4::from_rotation_translation(turn, Vec3::new(12., 1.5, -40.));
    let volume = |center: Vec3, rotation: Quat, size: Vec3, density: f32, albedo: [f32; 3]| {
        crate::FogVolume {
            center: world_from_camera.transform_point3(center),
            rotation: turn * rotation,
            size,
            density,
            albedo,
            edge_fade: 0.,
        }
    };
    let volumes = [
        // Behind the camera, beside the frame and beyond the volume: none
        // reaches a froxel.
        volume(
            Vec3::new(0., 0., 6.),
            Quat::IDENTITY,
            Vec3::splat(3.),
            0.5,
            [1., 0., 0.],
        ),
        volume(
            Vec3::new(-30., 0., -8.),
            Quat::IDENTITY,
            Vec3::splat(2.),
            0.5,
            [0., 1., 0.],
        ),
        volume(
            Vec3::new(0., 0., -30.),
            Quat::IDENTITY,
            Vec3::splat(4.),
            0.5,
            [0., 0., 1.],
        ),
        // Beside the camera, from behind it to in front of it.
        volume(
            Vec3::new(1.5, -1., 0.),
            Quat::IDENTITY,
            Vec3::new(1., 1., 12.),
            0.3,
            [0.2, 0.9, 0.5],
        ),
        // A tunnel holding the camera.
        volume(
            Vec3::new(0., 0., -4.),
            Quat::from_rotation_y(0.1),
            Vec3::new(6., 4., 20.),
            0.05,
            [0.5, 0.5, 1.],
        ),
        // Across the frame's left edge.
        volume(
            Vec3::new(-7.5, 0.5, -8.),
            Quat::from_rotation_y(0.4),
            Vec3::new(3., 2., 3.),
            0.2,
            [0.9, 0.3, 0.6],
        ),
        // Across the volume's far end.
        volume(
            Vec3::new(1., 1., -19.5),
            Quat::IDENTITY,
            Vec3::new(2., 2., 3.),
            0.15,
            [0.4, 0.8, 0.2],
        ),
        // Two overlapping boxes.
        volume(
            Vec3::new(0.5, 0., -9.),
            Quat::from_rotation_y(0.6) * Quat::from_rotation_x(0.3),
            Vec3::new(4., 3., 5.),
            0.2,
            [1., 0.5, 0.25],
        ),
        volume(
            Vec3::new(1.8, 0.6, -10.5),
            Quat::IDENTITY,
            Vec3::splat(3.),
            0.1,
            [0.2, 0.9, 0.6],
        ),
    ];
    let mut scene = Scene::new(&device, &queue);
    scene.update_fog_volumes(&device, &queue, &volumes).unwrap();
    let fog = Fog {
        density: 0.01,
        albedo: [1., 0.7, 0.4],
        anisotropy: 0.,
        ambient: 0.,
        length: 20.,
        ..Fog::default()
    };
    let mut frame = input(fog);
    let mut projection = projection();
    projection.z_axis.x = 0.1;
    projection.z_axis.y = -0.05;
    frame.camera = Camera {
        view: world_from_camera.inverse(),
        projection,
        eye: world_from_camera.w_axis.truncate(),
    };
    // An isotropic phase scatters 1 / (4 PI) of the illuminance toward the
    // camera, so each froxel scatters its albedo-weighted density.
    frame.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(0.3, -1., -0.4),
        color: [1.; 3],
        illuminance: 4. * std::f32::consts::PI,
        shadow: None,
        ..Default::default()
    });
    let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    let froxels = texels(&read(&device, &queue, renderer.fog_volumes()[0]));
    let local_from_world = volumes
        .map(|volume| Mat4::from_rotation_translation(volume.rotation, volume.center).inverse());
    let world_from_view = frame.camera.view.inverse();
    let mut reached = [0; 9];
    for z in 0..size[2] {
        for y in 0..size[1] {
            for x in 0..size[0] {
                let point =
                    world_from_view.transform_point3(froxel_center(&frame, size, [x, y, z]));
                let mut density = fog.density;
                let mut scattering = Vec3::from(fog.albedo) * fog.density;
                for (index, volume) in volumes.iter().enumerate() {
                    let local = local_from_world[index].transform_point3(point);
                    let added = volume.density * box_density(local, volume.size * 0.5);
                    density += added;
                    scattering += Vec3::from(volume.albedo) * added;
                    reached[index] += usize::from(added > 0.);
                }
                let froxel = froxels[((z * size[1] + y) * size[0] + x) as usize];
                assert!(
                    (froxel[3] - density).abs() <= 1e-3 * density + 1e-4,
                    "{point}: extinction {} against the boxes' {density}",
                    froxel[3]
                );
                for channel in 0..3 {
                    assert!(
                        (froxel[channel] - scattering[channel]).abs()
                            <= 2e-3 * scattering[channel] + 1e-4,
                        "{point} channel {channel}: scattering {} against the boxes' {}",
                        froxel[channel],
                        scattering[channel]
                    );
                }
            }
        }
    }
    assert!(
        reached[3..].iter().all(|&count| count > 50),
        "froxels inside each box: {reached:?}"
    );
}

/// The share of a box fog volume's density at `local` in the box of
/// `half_size` without edge fade: Godot's box `FogVolume`
/// (`volumetric_fog.glsl`), whose density fades in over the 0.1 m inside its
/// faces by its signed distance.
fn box_density(local: Vec3, half_size: Vec3) -> f32 {
    let q = local.abs() - half_size;
    let distance = q.max(Vec3::ZERO).length() + q.max_element().min(0.);
    let t = ((distance + 0.1) / 0.1).clamp(0., 1.);
    1. - t * t * (3. - 2. * t)
}

// Defect: a blended surface fogs itself at the wrong distance (a fragment's
// position w is one over its view depth). With no light in the medium, an
// unlit blended quad at a known depth keeps exactly the share of its colour
// that Beer-Lambert's law passes along its view ray.
#[test]
fn a_blended_surface_is_fogged_at_its_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let depth = 30.;
    let mut quad = test_support::cube();
    quad.meshes[0] = crate::asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                position: [x * 4., y * 4., -depth],
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    quad.materials[0].unlit = true;
    quad.materials[0].base = [1., 0.6, 0.3, 1.];
    quad.materials[0].alpha = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, quad);
    let fog = Fog {
        density: 0.02,
        length: 60.,
        ..Fog::default()
    };
    let frame = input(fog);
    let centre = |atmosphere: bool| {
        let renderer = render(
            &device,
            &queue,
            &mut scene,
            &frame,
            &settings(atmosphere),
            1,
        );
        let composite = texels(&read(&device, &queue, &renderer.targets().composite));
        composite[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize]
    };
    let [clear, fogged] = [false, true].map(centre);
    let (ndc, _) = froxel_ray(&frame, [SIZE[0], SIZE[1], 1], [SIZE[0] / 2, SIZE[1] / 2], 0);
    let transmittance = (-fog.density * depth * view_ray(&frame, ndc).length()).exp();
    for channel in 0..3 {
        let share = fogged[channel] / clear[channel];
        assert!(
            (share - transmittance).abs() < 5e-3,
            "channel {channel}: {} of the quad's colour against Beer-Lambert's {transmittance}",
            share
        );
    }
}

// Defect: a coverage-blended surface adds the fog's in-scatter whole rather
// than over its covered share, as Filament ef1a133's fade mode does
// (shaders/src/surface_main.fs 83-84 scales it in the transparent mode
// alone), or its colour is not scaled by its alpha. Porter and Duff's over
// of the fogged surface is the oracle: at alpha 0.5 the frame is half the
// surface fogged as at alpha 1 and half the frame behind it without the
// surface, alpha (c T + I) + (1 - alpha) behind, in a medium that scatters
// the hemisphere fill, so that I and the fogged sky behind are not zero.
#[test]
fn a_blended_surface_covers_its_fog_by_its_alpha() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let depth = 30.;
    let mut quad = test_support::cube();
    quad.meshes[0] = crate::asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                position: [x * 4., y * 4., -depth],
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    quad.materials[0].unlit = true;
    quad.materials[0].base = [1., 0.6, 0.3, 1.];
    quad.materials[0].alpha = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let mut scene = Scene::new(&device, &queue);
    let (ids, instance) = test_support::add_static(&device, &queue, &mut scene, quad);
    let fog = Fog {
        density: 0.02,
        length: 60.,
        ambient: 1.,
        ..Fog::default()
    };
    let mut frame = input(fog);
    frame.hemisphere_light = HemisphereLight {
        sky_color: [0.4, 0.5, 0.7],
        ground_color: [0.4, 0.5, 0.7],
        intensity: 1.,
    };
    let mut centre = |alpha: Option<f32>| {
        let mut values = scene.material(ids.materials[0]).unwrap();
        values.base[3] = alpha.unwrap_or(1.);
        scene
            .set_material(&queue, ids.materials[0], values)
            .unwrap();
        let mut state = *scene.instance(instance).unwrap();
        state.visible = alpha.is_some();
        scene.set_instance(&queue, instance, state).unwrap();
        let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
        let composite = texels(&read(&device, &queue, &renderer.targets().composite));
        composite[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize]
    };
    let [whole, half, behind] = [Some(1.), Some(0.5), None].map(&mut centre);
    let (ndc, _) = froxel_ray(&frame, [SIZE[0], SIZE[1], 1], [SIZE[0] / 2, SIZE[1] / 2], 0);
    let transmittance = (-fog.density * depth * view_ray(&frame, ndc).length()).exp();
    for channel in 0..3 {
        let in_scatter = whole[channel] - [1., 0.6, 0.3][channel] * transmittance;
        assert!(
            in_scatter > 0.02 && behind[channel] > 0.02,
            "channel {channel}: too little in-scatter ({in_scatter}) or fogged sky ({}) to tell \
             a share of it",
            behind[channel]
        );
        let expected = 0.5 * whole[channel] + 0.5 * behind[channel];
        assert!(
            (half[channel] - expected).abs() <= 5e-3 * expected + 1e-3,
            "channel {channel}: {} at alpha 0.5, against Porter and Duff's over {expected} \
             of {} at alpha 1 and {} behind",
            half[channel],
            whole[channel],
            behind[channel]
        );
    }
}

// Defect: additive glow adds the fog's in-scatter on top of a background
// that already holds it (D-44), so a black glow brightens the fog and N
// layers add it N times, or its own light is not dimmed by the medium in
// front of it. An unshadowed light at a known depth reaches the camera
// through Beer-Lambert's transmittance alone: in a medium that scatters the
// hemisphere fill, a glow of colour c at alpha 1 raises the frame by c T,
// and a black one leaves it unchanged.
#[test]
fn glow_adds_its_light_through_the_fog_and_none_of_its_in_scatter() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let depth = 30.;
    let fog = Fog {
        density: 0.02,
        length: 60.,
        ambient: 1.,
        ..Fog::default()
    };
    let mut frame = input(fog);
    frame.hemisphere_light = HemisphereLight {
        sky_color: [0.4, 0.5, 0.7],
        ground_color: [0.4, 0.5, 0.7],
        intensity: 1.,
    };
    let mut scene = Scene::new(&device, &queue);
    let mut centre = |color: Option<[f32; 3]>| {
        let vertices = match color {
            Some([r, g, b]) => [
                [-200., -200., -depth],
                [600., -200., -depth],
                [-200., 600., -depth],
            ]
            .map(|position| crate::effects::Glow {
                uv: [0.; 2],
                position,
                color: [r, g, b, 1.],
                kind: crate::effects::GlowKind::Uniform,
                soft_distance: 0.,
            })
            .to_vec(),
            None => Vec::new(),
        };
        scene
            .update_effects(
                &device,
                &queue,
                &[crate::effects::GlowBatch::new(&vertices)],
            )
            .unwrap();
        let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
        let composite = texels(&read(&device, &queue, &renderer.targets().composite));
        composite[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize]
    };
    let behind = centre(None);
    let (ndc, _) = froxel_ray(&frame, [SIZE[0], SIZE[1], 1], [SIZE[0] / 2, SIZE[1] / 2], 0);
    let transmittance = (-fog.density * depth * view_ray(&frame, ndc).length()).exp();
    for color in [[0.; 3], [1., 0.6, 0.3]] {
        let glowing = centre(Some(color));
        for channel in 0..3 {
            assert!(
                behind[channel] > 0.02,
                "channel {channel}: too little fog ({}) to tell its in-scatter",
                behind[channel]
            );
            let added = glowing[channel] - behind[channel];
            let expected = color[channel] * transmittance;
            assert!(
                (added - expected).abs() <= 5e-3 * expected + 1e-3,
                "glow {color:?} channel {channel}: added {added} over {} behind, against its \
                 light through Beer-Lambert's {transmittance}, {expected}",
                behind[channel]
            );
        }
    }
}

// Defect: the sky ignores `Fog::sky_affect`, it reaches the surfaces too, or
// it scales one part of the fog (its scattering or its transmittance) alone.
// Godot's sky affect (b130438 sky.glsl) mixes the sky with the fogged sky:
// at 0 the sky stays as without fog while surfaces fog as at 1, and at 0.5
// each sky texel lies halfway between those two frames.
#[test]
fn the_sky_takes_its_sky_affect_of_the_fog() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    add_box(
        &device,
        &queue,
        &mut scene,
        Vec3::new(0., -1., -6.),
        Vec3::new(4., 1., 3.),
    );
    // The medium scatters the hemisphere fill, so the sky's fog both dims it
    // and adds light.
    let mut frame = input(Fog {
        density: 0.05,
        length: 30.,
        ambient: 1.,
        ..Fog::default()
    });
    frame.hemisphere_light = HemisphereLight {
        sky_color: [0.4, 0.5, 0.7],
        ground_color: [0.1, 0.1, 0.1],
        intensity: 1.,
    };
    frame.backdrop = Backdrop::Color([0.2, 0.3, 0.45]);
    let mut composite = |frame: &FrameInput, atmosphere: bool| {
        let renderer = render(&device, &queue, &mut scene, frame, &settings(atmosphere), 1);
        texels(&read(&device, &queue, &renderer.targets().composite))
    };
    let clear = composite(&frame, false);
    let whole = composite(&frame, true);
    frame.fog.sky_affect = 0.;
    let none = composite(&frame, true);
    frame.fog.sky_affect = 0.5;
    let half = composite(&frame, true);
    // The frame's top row looks up into the sky, whose backdrop is one colour.
    let sky_colour = clear[0];
    let sky: Vec<_> = (0..clear.len())
        .filter(|&texel| clear[texel] == sky_colour)
        .collect();
    assert!(
        sky.len() < clear.len(),
        "the frame holds no surface: {sky_colour:?}"
    );
    assert!(whole[0] != clear[0], "the whole fog left the sky clear");
    for texel in 0..clear.len() {
        if sky.contains(&texel) {
            assert_eq!(
                none[texel], clear[texel],
                "texel {texel}: no sky affect fogged the sky"
            );
            for channel in 0..3 {
                let midway = (clear[texel][channel] + whole[texel][channel]) / 2.;
                assert!(
                    (half[texel][channel] - midway).abs() < 2e-3,
                    "texel {texel} channel {channel}: half the sky affect gave {} against {midway}",
                    half[texel][channel]
                );
            }
        } else {
            assert_eq!(
                none[texel], whole[texel],
                "texel {texel}: the sky affect fogged a surface"
            );
        }
    }
}

// Defect: a light's shadow opacity does not lighten its shadow, lightens it
// on surfaces or in the medium alone, or scales the light rather than its
// shadow. Godot's shadow_opacity blends the shadow toward unshadowed,
// mix(1, shadow, opacity), and lighting is linear in it: at 0.5 each
// surface texel and froxel lies halfway between the light without a shadow
// and with its whole shadow, and at 0 it is as without one.
#[test]
fn shadow_opacity_blends_a_lights_shadow_on_surfaces_and_in_the_medium() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.05,
        anisotropy: 0.3,
        length: 20.,
        ..Fog::default()
    };
    for (label, local) in [("scene light", true), ("directional light", false)] {
        // Each froxel's in-scatter and the frame without fog, of a floor and
        // a slab above it shadowing part of it and of the medium, lit by the
        // light with a shadow at `opacity`, or without one.
        let observe = |opacity: Option<f32>| {
            let mut scene = Scene::new(&device, &queue);
            add_box(
                &device,
                &queue,
                &mut scene,
                Vec3::new(0., -2., -10.),
                Vec3::new(20., 1., 20.),
            );
            add_box(
                &device,
                &queue,
                &mut scene,
                Vec3::new(0., 1., -8.),
                Vec3::new(3., 0.2, 3.),
            );
            let mut frame = input(fog);
            if local {
                scene
                    .add_light(
                        &device,
                        &queue,
                        Light {
                            position: Vec3::new(0., 3., -8.),
                            shape: LightShape::Spot {
                                direction: Vec3::NEG_Y,
                                inner_angle: 0.6,
                                outer_angle: 0.9,
                                radius: LightShape::DEFAULT_RADIUS,
                            },
                            intensity: 60.,
                            range: 12.,
                            casts_shadow: opacity.is_some(),
                            shadow_opacity: opacity.unwrap_or(1.),
                            ..Light::default()
                        },
                    )
                    .unwrap();
            } else {
                frame.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.2, -1., 0.1),
                    illuminance: 3.,
                    shadow: opacity.map(|_| DirectionalShadow {
                        distance: 30.,
                        cascades: 2,
                    }),
                    shadow_opacity: opacity.unwrap_or(1.),
                    ..DirectionalLight::default()
                });
            }
            let fogged = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
            let medium: Vec<f32> = texels(&read(&device, &queue, fogged.fog_volumes()[0]))
                .into_iter()
                .flat_map(|froxel| [froxel[0], froxel[1], froxel[2]])
                .collect();
            let unfogged = render(&device, &queue, &mut scene, &frame, &settings(false), 1);
            let surfaces: Vec<f32> = texels(&read(&device, &queue, &unfogged.targets().composite))
                .into_iter()
                .flat_map(|texel| [texel[0], texel[1], texel[2]])
                .collect();
            [medium, surfaces]
        };
        let unshadowed = observe(None);
        let shadowed = observe(Some(1.));
        let half = observe(Some(0.5));
        let clear = observe(Some(0.));
        for (part, receiver) in ["medium", "surfaces"].into_iter().enumerate() {
            let (unshadowed, shadowed, half) = (&unshadowed[part], &shadowed[part], &half[part]);
            let darkened = unshadowed
                .iter()
                .zip(shadowed)
                .filter(|(lit, dark)| *lit - *dark > 1e-2 * *lit + 1e-4)
                .count();
            assert!(
                darkened > 100,
                "{label}: the slab shadowed {darkened} values of the {receiver}"
            );
            for (index, ((lit, dark), blended)) in
                unshadowed.iter().zip(shadowed).zip(half).enumerate()
            {
                let expected = (lit + dark) / 2.;
                assert!(
                    (blended - expected).abs() <= 2e-3 * lit.abs() + 1e-4,
                    "{label}: {receiver} value {index} is {blended} at shadow opacity 0.5, halfway from {dark} to {lit} is {expected}"
                );
            }
            assert!(
                clear[part] == *unshadowed,
                "{label}: shadow opacity 0 drew a shadow on the {receiver}"
            );
        }
    }
}

// Defect: the filter overwrites the previous frame's volume but leaves its
// old camera label. A submitted frame retried without finish_frame must
// reject that volume. Black albedo scatters no light: any nonzero RGB in
// the retry's froxels is illumination retained from the overwritten volume.
#[test]
fn a_submitted_filtered_frame_is_not_reprojected_as_previous_on_retry() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let settings = Settings {
        fog_filter: true,
        ..settings(true)
    };
    let mut scene = Scene::new(&device, &queue);
    let mut frame = input(Fog {
        density: 0.05,
        length: 10.,
        albedo: [0.; 3],
        ambient: 1.,
        ..Default::default()
    });
    frame.hemisphere_light = HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: 1.,
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(&device, "fog retry", SIZE, gbuffer::COLOR);
    for step in 0..3 {
        frame.fog.albedo = if step == 1 { [1.; 3] } else { [0.; 3] };
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &frame,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        if step != 1 {
            renderer.finish_frame(&mut scene);
        }
        let froxels = texels(&read(&device, &queue, renderer.fog_volumes()[1]));
        let light = froxels
            .iter()
            .flat_map(|texel| &texel[..3])
            .copied()
            .fold(0f32, f32::max);
        if step == 1 {
            assert!(
                light > 0.,
                "the submitted volume must hold light to expose stale reprojection"
            );
        } else {
            assert_eq!(
                light, 0.,
                "step {step}: black albedo cannot scatter prior illumination"
            );
        }
    }
}

/// An unlit opaque square facing +Z centred on `centre`, `2 half` metres
/// across, of `colour`.
fn unlit_square(centre: Vec3, half: f32, colour: [f32; 4]) -> crate::asset::Asset {
    let mut square = test_support::cube();
    square.meshes[0] = crate::asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                position: (centre + Vec3::new(x, y, 0.) * half).to_array(),
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    square.materials[0].unlit = true;
    square.materials[0].base = colour;
    square
}

// Defects: the air composed in front of the fog (the fog's light dimmed by
// the air) or beside it (neither dimming the other), or the sky taking the
// air a second time from the volume (the sky-view table already holds it).
// The three frames share one layout, so a slice read at the wrong depth
// would cancel here; aerial_slices_past_the_fogs_length_hold_the_air_to_their_depth
// checks that against a closed form. The oracle is the architecture's composition, fog over
// air (Wicked Engine 4323a33 aerialPerspectiveCS.hlsl 82-83): each pixel
// shows the fog's light plus the fog's transmittance over the air's light
// and the air's transmittance over the surface, with the fog alone and the
// air alone measured in frames of their own: the fog alone with aerial
// perspective at 0, the air alone through a medium of the same length too
// thin to dim anything (1e-6 per metre; at 0 the fog would not run), so
// the three volumes share their slices. Unlit squares of 0 and
// then 1 at 40 m (inside the fog's 60 m) and at 200 m (beyond it) give each
// part's light (the square of 0) and transmittance (the difference); a
// strength of 50 makes their air 2 km and 10 km deep. The sun lights the
// air alone (fog energy 0). And the sky shows what it shows with aerial
// perspective at 0.
#[test]
fn the_fog_lies_over_the_air_and_the_sky_takes_the_fog_alone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.02,
        length: 60.,
        ..Fog::default()
    };
    let mut base = input(fog);
    base.backdrop = Backdrop::Color([0.5; 3]);
    base.directional_lights[0] = Some(DirectionalLight {
        direction: -Vec3::new(0., 0.6, 0.8),
        illuminance: 1000.,
        fog_energy: 0.,
        ..DirectionalLight::default()
    });
    let depths = [40., 200.];
    let projection = projection();
    // Each square's pixel: the left at 40 m, the right at 200 m.
    let columns = [-0.3f32, 0.3].map(|ndc_offset| {
        let ndc = projection.x_axis.x * ndc_offset;
        ((ndc + 1.) / 2. * SIZE[0] as f32) as u32
    });
    let at = |column: u32| (SIZE[1] / 2 * SIZE[0] + column) as usize;
    // The squares' and the sky's texels of a frame with `aerial` strength
    // and the fog's `density`, the squares of `colour`.
    let frame = |aerial: f32, density: f32, colour: f32| {
        let mut scene = Scene::new(&device, &queue);
        for (depth, side) in depths.into_iter().zip([-0.3, 0.3]) {
            test_support::add_static(
                &device,
                &queue,
                &mut scene,
                unlit_square(
                    Vec3::new(side * depth, 0., -depth),
                    0.08 * depth,
                    [colour, colour, colour, 1.],
                ),
            );
        }
        let mut frame = base;
        frame.fog.density = density;
        frame.environment = crate::FrameEnvironment::Sky(crate::Sky {
            aerial_perspective: aerial,
            ..crate::Sky::default()
        });
        let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
        let composite = texels(&read(&device, &queue, &renderer.targets().composite));
        (columns.map(|column| composite[at(column)]), composite[0])
    };
    // Each square's light and transmittance, and the sky's texel.
    let parts = |aerial: f32, density: f32| {
        let (black, sky) = frame(aerial, density, 0.);
        let (white, _) = frame(aerial, density, 1.);
        let squares: [([f32; 3], [f32; 3]); 2] = std::array::from_fn(|square| {
            (
                std::array::from_fn(|c| black[square][c]),
                std::array::from_fn(|c| white[square][c] - black[square][c]),
            )
        });
        (squares, sky)
    };
    let (fog_alone, fog_sky) = parts(0., fog.density);
    let (air_alone, _) = parts(50., 1e-6);
    let (both, both_sky) = parts(50., fog.density);
    for (square, depth) in depths.into_iter().enumerate() {
        let ((fog_light, fog_through), (air_light, air_through)) =
            (fog_alone[square], air_alone[square]);
        let (light, through) = both[square];
        for c in 0..3 {
            assert!(
                fog_through[c] < 0.9 && air_through[c] < 0.99 && air_light[c] > 0.,
                "{depth} m channel {c}: the fog passes {}, the air {} and adds {}",
                fog_through[c],
                air_through[c],
                air_light[c]
            );
            let expected_light = fog_light[c] + fog_through[c] * air_light[c];
            let expected_through = fog_through[c] * air_through[c];
            assert!(
                (light[c] / expected_light - 1.).abs() < 0.01
                    && (through[c] / expected_through - 1.).abs() < 0.01,
                "{depth} m channel {c}: light {} and transmittance {}, the fog over the air {expected_light} and {expected_through}",
                light[c],
                through[c]
            );
        }
    }
    assert!(fog_sky[0] < 0.5, "the fog dims the sky: {fog_sky:?}");
    for c in 0..3 {
        assert!(
            (both_sky[c] - fog_sky[c]).abs() <= fog_sky[c] / 1024.,
            "channel {c}: the sky shows {} with the air, {} without",
            both_sky[c],
            fog_sky[c]
        );
    }
}

// Defect: aerial perspective coming into effect (a sky's strength rising
// from 0) starts the fog's froxel history over, though only the integrated
// volume's depth changes, so the fog pops. The oracle is equivalence: the
// froxels never depend on aerial perspective, which joins at the
// integration, so the froxels of each frame after the strength rises from
// 0 equal, texel for texel, those of the same frames of a run with it at 1
// throughout. A restarted history differs wherever a point light's falloff
// makes the jittered samples differ.
#[test]
fn aerial_perspective_coming_into_effect_keeps_the_froxels_history() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.05,
        anisotropy: 0.,
        length: 30.,
        ..Fog::default()
    };
    let mut scene = Scene::new(&device, &queue);
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0.5, 0.3, -6.),
                shape: LightShape::Point {
                    radius: LightShape::DEFAULT_RADIUS,
                },
                intensity: 20.,
                range: 15.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();
    let settings = settings(true);
    let output = crate::view::targets::target(&device, "fog frames", SIZE, gbuffer::COLOR);
    // The froxels of frames 4 and 5 under a sky whose strength is `early`
    // for frames 0 to 3 and 1 after.
    let mut froxels_after = |early: f32| {
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let mut written = Vec::new();
        for frame_index in 0..6 {
            let mut frame = input(fog);
            frame.camera_cut = frame_index == 0;
            frame.environment = crate::FrameEnvironment::Sky(crate::Sky {
                aerial_perspective: if frame_index < 4 { early } else { 1. },
                ..crate::Sky::default()
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &frame,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
            if frame_index >= 4 {
                written.push(texels(&read(&device, &queue, renderer.fog_volumes()[0])));
            }
        }
        written
    };
    let (rising, throughout) = (froxels_after(0.), froxels_after(1.));
    for (frame, (rising, throughout)) in rising.iter().zip(&throughout).enumerate() {
        assert!(
            throughout.iter().any(|texel| texel[0] > 1e-3),
            "the light lights no froxel"
        );
        let differing = rising
            .iter()
            .zip(throughout)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            differing,
            0,
            "frame {}: {differing} froxels differ from a run with aerial perspective throughout",
            frame + 4
        );
    }
}

// Defect: the aerial slices past a fog's length written at other depths
// than the frame reads them at (fog_layout_aerial_depth and
// fog_volume_slice disagreeing once the length is not 0, as without its
// `length +`). The oracle is analytic: with no light the air
// and a medium too thin to dim anything (1e-6 per metre) add no light, so
// an unlit white square 1,000 m out, past the fog's 400 m, shows the air's
// transmittance alone, which at strength 10 is the closed form of 10 km of
// ground-level air (Rayleigh's scattering and Mie's extinction at sea
// level; ozone's tent is empty below 10 km), averaged over the channels as
// the volume stores it, within 1 %.
#[test]
fn aerial_slices_past_the_fogs_length_hold_the_air_to_their_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let depth = 1000.;
    let strength = 10.;
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(
        &device,
        &queue,
        &mut scene,
        unlit_square(Vec3::new(0., 0., -depth), 0.1 * depth, [1.; 4]),
    );
    let mut frame = input(Fog {
        density: 1e-6,
        length: 400.,
        ..Fog::default()
    });
    frame.environment = crate::FrameEnvironment::Sky(crate::Sky {
        aerial_perspective: strength,
        ..crate::Sky::default()
    });
    let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
    let composite = texels(&read(&device, &queue, &renderer.targets().composite));
    let column = [SIZE[0] / 2, SIZE[1] / 2];
    let shown = composite[(column[1] * SIZE[0] + column[0]) as usize];
    let (ndc, _) = froxel_ray(&frame, [SIZE[0], SIZE[1], 1], column, 0);
    let metres = f64::from(depth * view_ray(&frame, ndc).length() * strength);
    let extinction = [
        5.802e-6 + 4.440e-6,
        13.558e-6 + 4.440e-6,
        33.1e-6 + 4.440e-6,
    ];
    let expected = extinction
        .iter()
        .map(|sigma: &f64| (-sigma * metres).exp())
        .sum::<f64>()
        / 3.;
    for (channel, &through) in shown[..3].iter().enumerate() {
        let through = f64::from(through);
        assert!(
            (through / expected - 1.).abs() < 0.01,
            "channel {channel}: the square shows {through}, the closed form of {metres} m of air {expected}"
        );
    }
}

// Defect: a surface nearer than the volume's first slice takes that slice
// whole, so with the fog off the air hazes a surface 0.1 m from the eye as
// much as one 7.8 m out (the first aerial slice: 32 km × (0.5 / 32)²), or
// fades it by another law than the air's. The oracle is the aerial
// volume's own near field (shading/sky.wgsl sample_aerial_volume, Bevy's
// and Wicked Engine's practice): along a ray, what lies within the aerial
// volume's first 31.25 m is that slice's air faded linearly by distance,
// and that slice's transmittance is the closed form of ground-level air,
// as in aerial_slices_past_the_fogs_length_hold_the_air_to_their_depth.
// At a strength of 640, unlit squares at view depths of 0.1 m, 3.906 25 m
// (half the first aerial slice's) and 7.8125 m (its own) each take a share
// distance / 31.25 m of 20 km of air, whose transmittance, the channels'
// mean of exp(-σ 20 km), is 0.66. A white square less a black one shows
// the transmittance, 1 - share × (1 - 0.66), to within 1 % (the closed
// form's own); a black square shows the air's in-scatter, lit by a sun,
// which over one ray is linear in distance: the near squares show depth /
// 7.8125 m of what a square at 7.8125 m on their ray shows, to within 1 %
// (half-float rounding). Unfaded, the near squares show 0.92, the slice's
// transmittance, and its whole in-scatter.
#[test]
fn air_nearer_than_the_first_aerial_slice_fades_as_the_aerial_volume_does() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let strength = 640.;
    let mut frame = input(Fog::default());
    frame.camera.projection = crate::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, 0.01);
    frame.environment = crate::FrameEnvironment::Sky(crate::Sky {
        aerial_perspective: strength,
        ..crate::Sky::default()
    });
    frame.directional_lights[0] = Some(DirectionalLight {
        direction: -Vec3::new(0., 0.6, 0.8),
        illuminance: 1000.,
        ..DirectionalLight::default()
    });
    let slice_depth = 7.8125;
    let placed = [
        ([40, SIZE[1] / 2], 0.1),
        ([80, SIZE[1] / 2], slice_depth / 2.),
        ([120, SIZE[1] / 2], slice_depth),
    ];
    // Each square's pixel, its view ray and the texels of a frame of unlit
    // squares of `colour` at `depths` along the rays. The fog does not run
    // (`Settings::atmosphere` off), so the volume holds the air alone.
    let pixels = placed.map(|(column, _)| (column[1] * SIZE[0] + column[0]) as usize);
    let rays = placed.map(|(column, _)| {
        let (ndc, _) = froxel_ray(&frame, [SIZE[0], SIZE[1], 1], column, 0);
        view_ray(&frame, ndc)
    });
    let shown = |colour: f32, depths: [f32; 3]| {
        let mut scene = Scene::new(&device, &queue);
        for (ray, depth) in rays.iter().zip(depths) {
            test_support::add_static(
                &device,
                &queue,
                &mut scene,
                unlit_square(*ray * depth, 0.03 * depth, [colour, colour, colour, 1.]),
            );
        }
        let renderer = render(&device, &queue, &mut scene, &frame, &settings(false), 1);
        let composite = texels(&read(&device, &queue, &renderer.targets().composite));
        pixels.map(|at| composite[at])
    };
    let depths = placed.map(|(_, depth)| depth);
    let (black, white) = (shown(0., depths), shown(1., depths));
    let at_slice = shown(0., [slice_depth; 3]);
    // The aerial volume's first slice: 31.25 m along the ray, times the
    // strength, of ground-level air (Rayleigh's scattering and Mie's
    // extinction at sea level).
    let first_slice = 31.25;
    let metres = f64::from(first_slice * strength);
    let slice_through = [
        5.802e-6 + 4.440e-6,
        13.558e-6 + 4.440e-6,
        33.1e-6 + 4.440e-6,
    ]
    .map(|sigma: f64| (-sigma * metres).exp())
    .iter()
    .sum::<f64>()
        / 3.;
    for (square, depth) in depths.into_iter().enumerate() {
        let share = f64::from(depth * rays[square].length() / first_slice);
        let expected = 1. - share * (1. - slice_through);
        for c in 0..3 {
            let through = f64::from(white[square][c] - black[square][c]);
            assert!(
                (through / expected - 1.).abs() < 0.01,
                "{depth} m channel {c}: the square shows {through}, {share} of the first aerial slice's air {expected}"
            );
            let slice_light = f64::from(at_slice[square][c]);
            assert!(slice_light > 0.01, "the sun lights no air: {at_slice:?}");
            let light = f64::from(black[square][c]) / slice_light;
            let expected_light = f64::from(depth / slice_depth);
            assert!(
                (light / expected_light - 1.).abs() < 0.01,
                "{depth} m channel {c}: {light} of the in-scatter 7.8125 m deep, the air's {expected_light}"
            );
        }
    }
}

/// Unlit white squares facing the camera at the origin, each centred on the
/// ray through pixel `column` of the frame `metres` from the eye, and the
/// pixel's index: what each pixel shows of white through the fog.
fn squares_at(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    frame: &FrameInput,
    placed: &[([u32; 2], f32)],
) -> Vec<usize> {
    placed
        .iter()
        .map(|&(column, metres)| {
            let (ndc, _) = froxel_ray(frame, [SIZE[0], SIZE[1], 1], column, 0);
            let ray = view_ray(frame, ndc).normalize();
            test_support::add_static(
                device,
                queue,
                scene,
                unlit_square(ray * metres, 0.03 * metres, [1.; 4]),
            );
            (column[1] * SIZE[0] + column[0]) as usize
        })
        .collect()
}

// Defects: the start measured as view depth rather than distance from the
// eye (a surface at the frame's edge then fogs from farther out than one at
// its centre the same distance away), in other units, or applied as a ramp
// (which fogs a surface just nearer than the start, or thins the fog just
// beyond it). The oracle is the closed form: with no light in the medium an
// unlit white square shows the transmittance, nearer than the start exactly
// as with the medium absent, and exp(-density (d - start)) at distance d
// beyond it, at the frame's centre, edge and corners alike, within the
// integration's slice tolerance: each froxel's density covers the step that
// ends at its slice's centre (Godot's integration) while its jittered
// sample spans half a slice either side, so any edge in the medium, this
// start's too, takes effect up to a slice nearer. The tolerance is the
// density over one slice's length along the ray at the start (2.8 % at
// most here), plus 0.002, the error with the start at 0.
#[test]
fn the_frames_medium_begins_its_start_distance_from_the_eye() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let fog = Fog {
        density: 0.02,
        length: 60.,
        start: 20.,
        ..Fog::default()
    };
    let frame = input(fog);
    let mut scene = Scene::new(&device, &queue);
    let row = SIZE[1] / 2;
    // The centre and the left edge 40 m away, a square 25 m away high in
    // the frame and one 50 m away low and right, and one nearer the eye
    // than the start, 15 m away.
    let beyond = [
        ([SIZE[0] / 2, row], 40.),
        ([8, row], 40.),
        ([SIZE[0] / 2, 20], 25.),
        ([150, 70], 50.),
    ];
    let near = ([120, row], 15.);
    let placed: Vec<_> = beyond.iter().copied().chain([near]).collect();
    let pixels = squares_at(&device, &queue, &mut scene, &frame, &placed);
    let mut composite = |atmosphere: bool| {
        let renderer = render(
            &device,
            &queue,
            &mut scene,
            &frame,
            &settings(atmosphere),
            1,
        );
        texels(&read(&device, &queue, &renderer.targets().composite))
    };
    let (fogged, clear) = (composite(true), composite(false));
    let near_pixel = pixels[beyond.len()];
    assert_eq!(
        fogged[near_pixel], clear[near_pixel],
        "the square nearer than the start is fogged"
    );
    let slices = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d)[2] as f32;
    for (&(column, metres), &pixel) in beyond.iter().zip(&pixels) {
        let (ndc, _) = froxel_ray(&frame, [SIZE[0], SIZE[1], 1], column, 0);
        let ray = view_ray(&frame, ndc).length();
        // The slice holding the start along this ray, and its length along
        // the ray (depth = length × unit²).
        let unit = (fog.start / ray / fog.length).sqrt();
        let slice = fog.length * 2. * unit / slices * ray;
        let tolerance = fog.density * slice + 0.002;
        let expected = -fog.density * (metres - fog.start);
        let shown = fogged[pixel][0].ln();
        assert!(
            (shown - expected).abs() <= tolerance,
            "pixel {column:?}, {metres} m away: optical depth {} against the closed form's {}, within {tolerance}",
            -shown,
            -expected
        );
    }
}

// Defect: the start applied to fog volumes, which are placed content. The
// oracle is the volume's own fog as without a frame medium: a square 12 m
// away behind a box of fog 6 to 10 m away shows, with a frame medium that
// starts at 20 m, exactly what it shows with no frame medium at all.
#[test]
fn a_fog_volume_nearer_than_the_start_still_fogs() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene
        .update_fog_volumes(
            &device,
            &queue,
            &[crate::FogVolume {
                center: Vec3::new(0., 0., -8.),
                size: Vec3::new(20., 20., 4.),
                density: 0.1,
                edge_fade: 0.,
                ..Default::default()
            }],
        )
        .unwrap();
    let base = input(Fog {
        length: 60.,
        start: 20.,
        ..Fog::default()
    });
    let pixel = squares_at(
        &device,
        &queue,
        &mut scene,
        &base,
        &[([SIZE[0] / 2, SIZE[1] / 2], 12.)],
    )[0];
    let mut centre = |density: f32| {
        let mut frame = base;
        frame.fog.density = density;
        let renderer = render(&device, &queue, &mut scene, &frame, &settings(true), 1);
        texels(&read(&device, &queue, &renderer.targets().composite))[pixel]
    };
    let (with_medium, volume_alone) = (centre(0.02), centre(0.));
    assert!(
        volume_alone[0] < 0.9,
        "the volume fogs nothing: {volume_alone:?}"
    );
    assert_eq!(
        with_medium, volume_alone,
        "the start reached the fog volume"
    );
}

// Defect: a start out of range left as given: NaN, negative or infinite
// starts making the medium vanish or the frame non-finite, or a start
// beyond the volume's reach fogging anything. The oracle is Fog::start's
// documented result over a grey sky, which shows the fog's transmittance:
// NaN, negative and infinite starts render as a start of 0; a start at the
// length still fogs the sky toward the frame's edges, where the volume's
// 60 m of view depth lies up to about 90 m away, every texel finite; and a
// start beyond that renders as no medium.
#[test]
fn out_of_range_starts_render_as_documented() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut base = input(Fog {
        density: 0.02,
        length: 60.,
        ..Fog::default()
    });
    base.backdrop = Backdrop::Color([0.5; 3]);
    squares_at(
        &device,
        &queue,
        &mut scene,
        &base,
        &[([SIZE[0] / 2, SIZE[1] / 2], 30.), ([20, 20], 50.)],
    );
    let mut composite = |start: f32, atmosphere: bool| {
        let mut frame = base;
        frame.fog.start = start;
        let renderer = render(
            &device,
            &queue,
            &mut scene,
            &frame,
            &settings(atmosphere),
            1,
        );
        texels(&read(&device, &queue, &renderer.targets().composite))
    };
    let (from_the_eye, clear) = (composite(0., true), composite(0., false));
    assert_ne!(from_the_eye, clear, "the medium fogs nothing");
    for start in [f32::NAN, -5., f32::INFINITY] {
        assert_eq!(composite(start, true), from_the_eye, "start {start}");
    }
    let at_length = composite(60., true);
    assert!(at_length.iter().flatten().all(|c| c.is_finite()));
    assert_ne!(at_length, clear, "a start at the length fogs nothing");
    for start in [100., 1000.] {
        assert_eq!(composite(start, true), clear, "start {start}");
    }
}

// Defect: the fog dropping the frame's medium at a reach nearer than the
// volume's farthest froxel (the frame's edge rather than its corner, or a
// lens offset taken with its sign), so a start the farthest froxels still
// lie beyond leaves them clear. The oracle is the frame's geometry: through
// a lens shifted down the bottom corners' rays are the longest, and a start
// just inside their distance, 95 % of it, still fogs the sky there.
#[test]
fn a_start_just_inside_the_farthest_corner_still_fogs_it() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut frame = input(Fog {
        density: 0.02,
        length: 60.,
        ..Fog::default()
    });
    frame.backdrop = Backdrop::Color([0.5; 3]);
    frame.camera.projection.z_axis.y = -0.4;
    let corner = view_ray(&frame, Vec2::new(-1., -1.)).length() * frame.fog.length;
    frame.fog.start = 0.95 * corner;
    let bottom_left = ((SIZE[1] - 1) * SIZE[0]) as usize;
    let mut sky = |atmosphere: bool| {
        let renderer = render(
            &device,
            &queue,
            &mut scene,
            &frame,
            &settings(atmosphere),
            1,
        );
        texels(&read(&device, &queue, &renderer.targets().composite))[bottom_left]
    };
    let (fogged, clear) = (sky(true), sky(false));
    assert!(
        fogged[0] < clear[0],
        "a start of {} m, inside the corner's {corner} m, leaves its sky clear: {fogged:?}",
        frame.fog.start
    );
}

// Field values leaking into the ordinary history would trail even
// after removal. Count changed froxels before filtering and check the
// spatial support against the bounds of the authored slab.
#[test]
fn field_intersections_are_current_and_leave_ordinary_history_intact() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uniform field"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        sample_count: 1,
        mip_level_count: 1,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &[255; 4],
        Default::default(),
        texture.size(),
    );
    let mut field = crate::FogField::new(
        scene
            .add_shader_resource(crate::ShaderResource::Texture3d(texture))
            .unwrap(),
    );
    field.volume.center = -Vec3::Z * 4.;
    field.volume.albedo = [0.; 3];
    field.volume.density = 0.25;
    let input = input(Fog {
        length: 16.,
        density: 0.125,
        albedo: [0.; 3],
        ..Default::default()
    });
    for quality in [FogQuality::Low, FogQuality::High] {
        let settings = Settings {
            fog_filter: false,
            fog_quality: quality,
            ..settings(true)
        };
        let mut counts = [0; 2];
        for (index, side) in [1., 20.].into_iter().enumerate() {
            field.emission = [1., 0., 0.];
            field.volume.size = Vec3::new(side, side, 4.);
            scene.update_fog_fields(&[field]).unwrap();
            let mut renderer = render(&device, &queue, &mut scene, &input, &settings, 1);
            // Change ordinary extinction and field emission at once. A
            // rejected ordinary sample would take 0.625 rather than the
            // V-7 blend (0.175). The field must take only the new value.
            let mut next = input;
            next.fog.density = 0.625;
            field.emission = [0., 1., 0.];
            scene.update_fog_fields(&[field]).unwrap();
            let output = crate::view::targets::target(&device, "edited fog", SIZE, gbuffer::COLOR);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render(
                &device,
                &queue,
                &mut encoder,
                &mut scene,
                &next,
                &settings,
                &output,
                None,
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);
            let [history, combined, _] = renderer.fog_volumes();
            let history = texels(&read(&device, &queue, history));
            let combined = texels(&read(&device, &queue, combined));
            let changed = history
                .iter()
                .filter(|v| v[..3] != [0.; 3] || (v[3] - 0.175).abs() > 0.0002)
                .count();
            assert_eq!(changed, 0, "a field entered ordinary history");
            assert!(
                combined.iter().all(|v| v[0] == 0.),
                "previous emission leaked"
            );
            let touched = combined.iter().filter(|v| v[1] > 0.).count();
            counts[index] = touched;
            // A centre inside the ordinary box must also lie in a
            // nonempty ray interval of the field at these same bounds.
            scene.update_fog_fields(&[]).unwrap();
            scene
                .update_fog_volumes(&device, &queue, &[field.volume])
                .unwrap();
            let ordinary = render(&device, &queue, &mut scene, &input, &settings, 1);
            let boxes = texels(&read(&device, &queue, ordinary.fog_volumes()[0]));
            let interior = boxes.iter().filter(|v| v[3] > 0.125).count();
            assert!(interior > 0);
            assert!(
                boxes
                    .iter()
                    .zip(&combined)
                    .all(|(b, f)| b[3] <= 0.125 || f[1] > 0.)
            );
            scene.update_fog_volumes(&device, &queue, &[]).unwrap();
            eprintln!(
                "{quality:?} {side}m field: {touched}/{} froxels, ordinary box {interior}, {changed} rejected or contaminated history texels",
                history.len()
            );
        }
        assert!(counts[0] > 0 && counts[0] < counts[1]);
    }
}
