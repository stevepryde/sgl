//! The dynamic GI volume in real frames, observed through the one sample
//! every view shades with (`dynamic_gi_irradiance`) and the frame's pixels:
//! an open volume holds a uniform environment's radiance at any spacing and
//! the hemisphere fill's irradiance, and a closed room's emitters' with
//! their bounces, damped, while light outside the room reaches no probe
//! inside but through its shadow opacity or as a light that casts none, and
//! the backs of single-sided walls keep the sky out of a room seen from
//! within and an inside-out box's light in; a back face moves a probe only
//! from within Wicked's reach, and as far as Wicked's does; the probes
//! record the share of their rays that reach the sky. A material that does
//! not emit into GI still blocks probe rays and reflects a lamp's light.
//! Dynamic GI replaces frame ambient inside the volume and fades back to
//! ambient over one probe spacing beyond it. The probes continue across
//! renderer resets, abandoned frames and render origin moves, light probe
//! captures as the last submitted frame left them, and restart for another
//! lattice or scene or after a frame that did not run them, while an origin
//! anywhere on a lattice scrolls it; and the scene refuses volumes that are
//! not lattices, are out of order or do not fit the device.
use super::buffers::BUDGET_PROBES;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, DynamicGiQuality, Settings};
use crate::shading::gbuffer;
use crate::{
    Backdrop, Camera, DynamicGiVolume, EnvironmentId, FrameInput, HemisphereLight, InstanceState,
    Mobility, Scene, test_support,
};
use glam::{Mat4, Vec3};

pub(super) const SIZE: [u32; 2] = [64, 64];

pub(super) fn settings(dynamic_gi: DynamicGiQuality) -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        dynamic_gi,
        ..Settings::default()
    }
}

/// A camera at `eye` looking down -Z, with no light, fill or environment.
pub(super) fn input(eye: Vec3) -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::from_translation(-eye),
        projection: crate::perspective(1., 1., 0.1),
        eye,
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
pub(super) fn uniform_environment(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    radiance: [f32; 3],
) -> EnvironmentId {
    let texel: Vec<u8> = radiance
        .iter()
        .chain(&[1.])
        .flat_map(|&value| test_support::to_half(value).to_le_bytes())
        .collect();
    scene
        .add_environment(device, queue, &test_support::environment([255; 4], &texel))
        .unwrap()
}

/// `frames` frames of `scene` seen as `input`, each submitted and finished.
pub(super) fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
    frames: usize,
) {
    let output = crate::view::targets::target(device, "dynamic GI frames", SIZE, gbuffer::COLOR);
    for _ in 0..frames {
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            device,
            queue,
            &mut encoder,
            scene,
            input,
            settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
    }
}

/// `dynamic_gi_irradiance` at each (position, normal) of `queries`, seen
/// along the normal, with the last frame's camera group 0, as a moving
/// instance's receiver there takes it, the volume's sample of open space
/// too: irradiance / PI in rgb, the volume's share in a.
pub(super) fn irradiance(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    queries: &[(Vec3, Vec3)],
) -> Vec<[f32; 4]> {
    irradiance_seen(device, queue, renderer, &along(queries), Receiver::Moving)
}

/// Each (position, normal) of `queries`, seen along the normal.
pub(super) fn along(queries: &[(Vec3, Vec3)]) -> Vec<(Vec3, Vec3, Vec3)> {
    queries
        .iter()
        .map(|&(position, normal)| (position, normal, normal))
        .collect()
}

/// A receiver on a static instance, which skips probes with no surface in
/// their cell, or on a moving one, which weighs them.
#[derive(Clone, Copy)]
pub(crate) enum Receiver {
    Static,
    Moving,
}

/// `dynamic_gi_irradiance` at each (position, normal, view toward the
/// viewer) of `queries` as `receiver` takes it: irradiance / PI in rgb, the
/// volume's share in a.
pub(crate) fn irradiance_seen(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    queries: &[(Vec3, Vec3, Vec3)],
    receiver: Receiver,
) -> Vec<[f32; 4]> {
    sample(device, queue, renderer, queries, receiver, "light_of")
}

/// `dynamic_gi_irradiance` at each (position, normal) of `queries`, seen
/// from above, as a moving receiver takes it: its sky visibility and its
/// share.
fn sky_visibility(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    queries: &[(Vec3, Vec3)],
) -> Vec<[f32; 2]> {
    let queries: Vec<_> = queries
        .iter()
        .map(|&(position, normal)| (position, normal, Vec3::Y))
        .collect();
    sample(
        device,
        queue,
        renderer,
        &queries,
        Receiver::Moving,
        "sky_of",
    )
    .iter()
    .map(|answer| [answer[0], answer[1]])
    .collect()
}

/// `dynamic_gi_irradiance` at each of `queries` as `receiver` takes it,
/// through `INDIRECT`'s `of` (`light_of` or `sky_of`).
fn sample(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    queries: &[(Vec3, Vec3, Vec3)],
    receiver: Receiver,
    of: &str,
) -> Vec<[f32; 4]> {
    let moving = matches!(receiver, Receiver::Moving);
    observe(
        device,
        queue,
        renderer,
        queries,
        &format!(
            "{of}(dynamic_gi_irradiance(queries[id.x].position.xyz,normalize(queries[id.x].normal.xyz),normalize(queries[id.x].normal.xyz),normalize(queries[id.x].view.xyz),0.,false,{moving}))"
        ),
    )
}

/// `expression` at each (position, normal, view) of `queries`, as
/// `irradiance` observes the sample.
fn observe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    queries: &[(Vec3, Vec3, Vec3)],
    expression: &str,
) -> Vec<[f32; 4]> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dynamic GI observation"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"{library}
{INDIRECT}
struct Query {{ position:vec4<f32>, normal:vec4<f32>, view:vec4<f32>, answer:vec4<f32> }}
@group(3) @binding(0) var<storage,read_write> queries:array<Query>;
@compute @workgroup_size(1) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {{
 queries[id.x].answer={expression};
}}
"#,
                library = crate::shading::lit_compute_library(),
            )
            .into(),
        ),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("dynamic GI observation"),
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
        label: Some("dynamic GI observation"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dynamic GI observation"),
                bind_group_layouts: &[Some(renderer.test_lit_layout()), None, None, Some(&layout)],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let words: Vec<f32> = queries
        .iter()
        .flat_map(|(position, normal, view)| {
            [
                position.extend(1.).to_array(),
                normal.extend(0.).to_array(),
                view.extend(0.).to_array(),
                [0.; 4],
            ]
        })
        .flatten()
        .collect();
    let buffer = crate::scene::buffer(
        device,
        "dynamic GI queries",
        bytemuck::cast_slice(&words),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, renderer.test_camera_lit(), &[]);
        pass.set_bind_group(3, &group, &[]);
        pass.dispatch_workgroups(queries.len() as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let words = test_support::read_words(device, queue, &buffer);
    words
        .chunks_exact(16)
        .map(|query| std::array::from_fn(|channel| f32::from_bits(query[12 + channel])))
        .collect()
}

/// The fixtures' surfaces for `indirect`, and the sample's light and sky
/// visibility for `sample`.
const INDIRECT: &str = r#"
fn light_of(light:VolumeLight)->vec4<f32> {
 return vec4(light.light,light.share);
}
fn sky_of(light:VolumeLight)->vec4<f32> {
 return vec4(light.sky_visibility,light.share,0.,0.);
}
"#;

/// Points and normals throughout a volume over -3..3 on each axis.
fn queries() -> Vec<(Vec3, Vec3)> {
    let points = [
        Vec3::new(0.3, -0.7, 1.1),
        Vec3::new(-2.6, 2.2, -1.9),
        Vec3::new(2.9, 0.1, 2.4),
    ];
    let normals = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1., 2., -3.),
    ];
    points
        .iter()
        .flat_map(|&point| normals.iter().map(move |&normal| (point, normal)))
        .collect()
}

const VOLUME: DynamicGiVolume = DynamicGiVolume {
    origin: Vec3::splat(-3.),
    spacing: Vec3::splat(2.),
    probes: [4, 4, 4],
};

fn close(actual: f32, expected: f32, tolerance: f32) -> bool {
    (actual - expected).abs() <= tolerance
}

// A closed unlit room has the same known radiance along every blend ray.
// Save submissions in queue order, without waiting between frames. Inspect
// the raw words before unpacking or the filter can hide a dropped lane.
#[test]
fn repeated_traces_preserve_the_rooms_rgb_channels() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let rgb = [0.5, 0.25, 0.125];
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_scale(Vec3::splat(10.)),
        Mobility::Static,
        |material| {
            material.unlit = true;
            material.base = [rgb[0], rgb[1], rgb[2], 1.];
        },
    );
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let input = input(Vec3::new(0., 0., 4.));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut frames = Vec::new();
    for _ in 0..16 {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        let volume = renderer.test_dynamic_gi().test_volume(0).unwrap();
        let rays = volume.rays.results.texture();
        let size = rays.size();
        let bytes = u64::from(size.width * size.height * 16);
        let counts = super::volume::probe_count(VOLUME.probes) * 4;
        let snapshot = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raw probe rays and counts"),
            size: bytes + 4 + counts,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            rays.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &snapshot,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 16),
                    rows_per_image: None,
                },
            },
            size,
        );
        encoder.copy_buffer_to_buffer(
            &volume.buffers.allocation,
            super::buffers::ALLOCATION_RAYS,
            &snapshot,
            bytes,
            4,
        );
        encoder.copy_buffer_to_buffer(&volume.buffers.ray_counts, 0, &snapshot, bytes + 4, counts);
        queue.submit([encoder.finish()]);
        frames.push((snapshot, bytes as usize / 4));
    }
    let mut submissions = 0;
    for (frame, (snapshot, offset)) in frames.iter().enumerate() {
        let words = test_support::read_words(&device, &queue, snapshot);
        let (results, counts) = words.split_at(*offset);
        let traced = counts[0] as usize;
        let blended = counts[1..].iter().sum::<u32>();
        if blended == 0 {
            continue;
        }
        let mut lit = 0;
        for (i, ray) in bytemuck::cast_slice::<u32, u8>(results)
            .chunks_exact(16)
            .take(traced)
            .enumerate()
        {
            // The other packed pairs carry direction and depth. Every unit
            // ray starts at least two metres inside this closed room. Allow
            // the 0.9 back-face depth scale and half-precision rounding.
            let half = |at: usize| test_support::half(&ray[at..at + 2]);
            let direction = Vec3::from_array([0, 2, 4].map(half));
            let depth = half(6);
            assert!(
                (direction.length() - 1.).abs() < 0.001 && depth >= 1.8 - 0.001,
                "frame {frame}, ray {i}: {direction:?}, depth {depth}"
            );
            let channels = [10, 8, 12].map(half);
            if channels != [0.; 3] {
                assert_eq!(channels, rgb, "frame {frame}, ray {i}");
                lit += 1;
            }
        }
        assert_eq!(lit, blended, "frame {frame} lost a whole RGB result");
        submissions += 1;
    }
    assert!(
        submissions > 1,
        "only observed {submissions} trace submissions"
    );
}

// Nothing to hit: every ray takes the environment's radiance, which a
// cosine-weighted mean over any hemisphere leaves as it is, so the volume
// holds that radiance as its irradiance / PI everywhere, in every direction,
// from the first frame.
#[test]
fn an_open_volume_holds_a_uniform_environments_radiance() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let radiance = [0.5, 0.25, 0.125];
    let environment = uniform_environment(&device, &queue, &mut scene, radiance);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    for (query, answer) in queries()
        .iter()
        .zip(irradiance(&device, &queue, &renderer, &queries()))
    {
        assert_eq!(answer[3], 1., "{query:?}: the volume's share");
        for channel in 0..3 {
            assert!(
                close(
                    answer[channel],
                    radiance[channel],
                    radiance[channel] * 0.005
                ),
                "{query:?}: {answer:?}"
            );
        }
    }
}

// No geometry can intercept these rays. Read the probe irradiance
// directly, before surface shading can mask an escaped sky contribution.
#[test]
fn light_grid_replaces_escaped_sky_with_local_light_at_the_probe() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0., 4., 0.]);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let corner = Vec3::splat(-4.);
    scene
        .set_light_grid(
            &device,
            &queue,
            Some(crate::LightGrid {
                origin: corner,
                cells: [1; 3],
                cell_size: Vec3::splat(8.),
                step: 0.,
            }),
        )
        .unwrap();
    let cell = crate::LightCell {
        irradiance: [0.5, 0., 0.],
        sky_visibility: 0.,
    };
    let region = crate::PreparedLightRegion::new(corner, [1; 3], &[cell]).unwrap();
    scene.write_light_cells(&queue, &region).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    for answer in irradiance(&device, &queue, &renderer, &queries()) {
        assert!(
            close(answer[0], 0.5, 0.005) && answer[1] < 0.001,
            "{answer:?}"
        );
    }
}

// The same open volume with probes 200 m apart, whose misses lie at 300 m,
// beyond what half precision holds squared (65504): every ray misses, so
// each depth texel holds one depth, its mean square the square of its
// mean, finite, and the sample takes the environment's radiance.
#[test]
fn an_open_volume_of_wide_spacing_keeps_finite_depth_moments() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let radiance = [0.5, 0.25, 0.125];
    let environment = uniform_environment(&device, &queue, &mut scene, radiance);
    let scale = 100.;
    let volume = DynamicGiVolume {
        origin: VOLUME.origin * scale,
        spacing: VOLUME.spacing * scale,
        ..VOLUME
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    // Each probe's interior depth texels: the probe in position, the texel
    // in normal.
    let [x, y, z] = volume.probes;
    let texels: Vec<(Vec3, Vec3, Vec3)> = (0..x)
        .flat_map(|x| {
            (0..y).flat_map(move |y| (0..z).map(move |z| Vec3::new(x as f32, y as f32, z as f32)))
        })
        .flat_map(|probe| {
            (0..16u32).flat_map(move |u| {
                (0..16u32).map(move |v| (probe, Vec3::new(u as f32, v as f32, 0.), Vec3::Z))
            })
        })
        .collect();
    let moments = observe(
        &device,
        &queue,
        &renderer,
        &texels,
        "textureLoad(dynamic_gi_probes,ddgi_probe_depth_pixel(vec3<u32>(queries[id.x].position.xyz),frame.dynamic_gi_cascades[0].probes)+vec2<u32>(queries[id.x].normal.xy),0,0)",
    );
    for (texel, moments) in texels.iter().zip(&moments) {
        let [mean, square, ..] = *moments;
        assert!(
            mean > 0. && square.is_finite() && close(square, mean * mean, mean * mean * 0.01),
            "{texel:?}: {moments:?}"
        );
    }
    let queries: Vec<(Vec3, Vec3)> = queries()
        .into_iter()
        .map(|(point, normal)| (point * scale, normal))
        .collect();
    for (query, answer) in queries
        .iter()
        .zip(irradiance(&device, &queue, &renderer, &queries))
    {
        for channel in 0..3 {
            assert!(
                close(
                    answer[channel],
                    radiance[channel],
                    radiance[channel] * 0.005
                ),
                "{query:?}: {answer:?}"
            );
        }
    }
}

// Nothing to hit, no environment and a hemisphere fill of red sky and blue
// ground: the rays' radiance is the field whose irradiance the fill is, so
// facing up the volume holds the sky's irradiance alone, facing down the
// ground's, and facing sideways half of each (pbr_hemisphere: their mix by
// n.y / 2 + 1 / 2, times the intensity).
#[test]
fn an_open_volume_holds_the_hemisphere_fills_irradiance() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.hemisphere_light = HemisphereLight {
        sky_color: [1., 0., 0.],
        ground_color: [0., 0., 1.],
        intensity: std::f32::consts::PI,
    };
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    let point = Vec3::new(0.3, -0.7, 1.1);
    let normals = [Vec3::Y, Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z];
    let queries: Vec<_> = normals.iter().map(|&normal| (point, normal)).collect();
    for (normal, answer) in normals
        .iter()
        .zip(irradiance(&device, &queue, &renderer, &queries))
    {
        let up = normal.y * 0.5 + 0.5;
        assert!(close(answer[0], up, 0.02), "{normal}: {answer:?}");
        assert!(close(answer[2], 1. - up, 0.02), "{normal}: {answer:?}");
    }
}

/// A static instance of `test_support::cube` with `material`'s changes,
/// posed by `pose`.
pub(super) fn add_cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    pose: Mat4,
    mobility: Mobility,
    material: impl FnOnce(&mut crate::asset::Material),
) {
    let mut cube = test_support::cube();
    material(&mut cube.materials[0]);
    let ids = scene.add_asset(device, queue, cube).unwrap();
    scene
        .add_instance(
            device,
            queue,
            InstanceState {
                model: ids.model,
                pose,
                visible: true,
                capture_visible: true,
            },
            mobility,
        )
        .unwrap();
}

/// A closed grey room ten metres across, its walls double-sided, about the
/// volume.
fn add_room(device: &wgpu::Device, queue: &wgpu::Queue, scene: &mut Scene) {
    add_cube(
        device,
        queue,
        scene,
        Mat4::from_scale(Vec3::splat(10.)),
        Mobility::Static,
        |material| {
            material.base = [0.5, 0.5, 0.5, 1.];
            material.metallic = 0.;
        },
    );
}

// A point light and the sun outside a closed room light the outside of its
// walls and, through them, the inside faces turned toward them: a probe
// hit takes the visibility of a light that casts a shadow from a ray, so
// none of it reaches a probe inside. At shadow opacity 0 no ray is cast and
// it does, and a light that casts no shadow lights the hit unoccluded, as
// it lights every other receiver.
#[test]
fn light_outside_a_closed_room_reaches_its_probes_only_without_a_shadow() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut maxima = Vec::new();
    for (casts_shadow, shadow_opacity) in [(true, 1.), (true, 0.), (false, 1.)] {
        let mut scene = Scene::new(&device, &queue);
        add_room(&device, &queue, &mut scene);
        scene
            .add_light(
                &device,
                &queue,
                crate::Light {
                    position: Vec3::new(7., 0., 0.),
                    intensity: 200.,
                    range: 30.,
                    casts_shadow,
                    shadow_opacity,
                    ..Default::default()
                },
            )
            .unwrap();
        scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
        let mut input = input(Vec3::new(0., 0., 4.));
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::new(-1., -0.2, 0.1),
            illuminance: 20.,
            shadow: casts_shadow.then(crate::DirectionalShadow::default),
            shadow_opacity,
            ..Default::default()
        });
        let settings = settings(DynamicGiQuality::High);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            3,
        );
        let answers = irradiance(&device, &queue, &renderer, &queries());
        assert!(answers.iter().all(|answer| answer[3] == 1.));
        maxima.push(
            answers
                .iter()
                .flat_map(|answer| answer[..3].to_vec())
                .fold(0f32, f32::max),
        );
    }
    assert_eq!(maxima[0], 0., "light leaked into the room");
    assert!(maxima[1] > 0.01, "{maxima:?}");
    assert!(maxima[2] > 0.01, "{maxima:?}");
}

/// What the volume holds facing down over a grey floor `floor_half` metres
/// to each side, its top at height 0, under a static black cube posed by
/// `occluder`, if any, whose material casts a directional shadow where its
/// flag says so, lit by `point` or `sun` alone, its rays traced in hardware
/// where `hardware`: each query's red, irradiance / PI.
fn floor_under(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    floor_half: f32,
    occluder: Option<(Mat4, bool)>,
    (point, sun): (Option<crate::Light>, Option<crate::DirectionalLight>),
    hardware: bool,
) -> Vec<f32> {
    let mut scene = Scene::new(device, queue);
    let mut floor = test_support::cube();
    floor.materials[0].base = [0.5, 0.5, 0.5, 1.];
    floor.materials[0].metallic = 0.;
    add_static(
        device,
        queue,
        &mut scene,
        floor,
        Mat4::from_translation(Vec3::new(0., -0.1, 0.))
            * Mat4::from_scale(Vec3::new(2. * floor_half, 0.2, 2. * floor_half)),
    );
    if let Some((pose, casts_directional_shadow)) = occluder {
        let mut block = test_support::cube();
        block.materials[0].base = [0., 0., 0., 1.];
        block.materials[0].metallic = 0.;
        block.materials[0].casts_directional_shadow = casts_directional_shadow;
        add_static(device, queue, &mut scene, block, pose);
    }
    if let Some(light) = point {
        scene.add_light(device, queue, light).unwrap();
    }
    scene
        .set_dynamic_gi_volumes(
            device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., 1., -4.),
                spacing: Vec3::splat(2.),
                probes: [5, 2, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 2., 6.));
    input.directional_lights[0] = sun;
    let settings = Settings {
        hardware_ray_tracing: hardware,
        ..settings(DynamicGiQuality::High)
    };
    let mut renderer = TestRenderer::for_test(device, queue, SIZE, &settings);
    render(
        device,
        queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    let queries = [
        Vec3::new(0.3, 1.6, 0.1),
        Vec3::new(-1.3, 2.2, 1.1),
        Vec3::new(1.7, 1.4, -0.6),
        Vec3::new(-0.9, 2.6, -1.8),
    ]
    .map(|point| (point, Vec3::NEG_Y));
    irradiance(device, queue, &renderer, &queries)
        .iter()
        .map(|answer| answer[0])
        .collect()
}

// A light's size reaches the volume's visibility rays as it reaches
// ray-traced shadows (S3D-5): a ray toward a point light ends at a point of
// its sphere, one toward the sun within its disc. A point light 5 cm above
// a small block, and the sun straight above a plate as wide as the floor
// below it, hide their centres from all of the floor, so at size 0 none of
// their light reaches it and the probes facing it hold nothing. A metre's
// radius, and an angular diameter of 60°, put most of each light past its
// occluder: every floor point then sees 0.82 to 0.88 of the light, by a
// CPU estimate of light_surface.wgsl's sampling against the occluder's
// box, so the probes hold that share of what they hold when the light
// casts no shadow. Plausible defects: a visibility ray toward the light's
// centre or the sun's direction whatever its size, the size dropped from
// the light's record or the frame's directional light, and a ray ending
// short of the drawn point.
#[test]
fn a_lights_size_lets_its_visibility_rays_past_an_occluder() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let point = |radius: f32, casts_shadow: bool| crate::Light {
        position: Vec3::new(0., 6., 0.),
        shape: crate::LightShape::Point { radius },
        intensity: 200.,
        range: 30.,
        casts_shadow,
        ..Default::default()
    };
    let block = Mat4::from_translation(Vec3::new(0., 5.7, 0.)) * Mat4::from_scale(Vec3::splat(0.5));
    let sun = |angular_diameter: f32, casts_shadow: bool| crate::DirectionalLight {
        direction: Vec3::NEG_Y,
        illuminance: 20.,
        shadow: casts_shadow.then(crate::DirectionalShadow::default),
        angular_diameter,
        ..Default::default()
    };
    let plate =
        Mat4::from_translation(Vec3::new(0., 40., 0.)) * Mat4::from_scale(Vec3::new(10., 0.2, 10.));
    for (label, floor_half, occluder, [hard, soft, unshadowed]) in [
        (
            "point light",
            10.,
            block,
            [
                (Some(point(0., true)), None),
                (Some(point(1., true)), None),
                (Some(point(1., false)), None),
            ],
        ),
        (
            "sun",
            5.,
            plate,
            [
                (None, Some(sun(0., true))),
                (None, Some(sun(60f32.to_radians(), true))),
                (None, Some(sun(60f32.to_radians(), false))),
            ],
        ),
    ] {
        let [hard, soft, unshadowed] = [hard, soft, unshadowed].map(|lights| {
            floor_under(
                &device,
                &queue,
                floor_half,
                Some((occluder, true)),
                lights,
                false,
            )
        });
        assert!(
            hard.iter().all(|&red| red == 0.),
            "{label} of size 0 reached the floor: {hard:?}"
        );
        for (&red, &open) in soft.iter().zip(&unshadowed) {
            assert!(open > 0.01, "{label} unshadowed: {unshadowed:?}");
            let share = red / open;
            assert!(
                (0.7..=0.97).contains(&share),
                "{label} with a size: {share} of its unshadowed light ({soft:?} of {unshadowed:?})"
            );
        }
    }
}

// A rectangle light lying on its fixture's face (#228), as a game's
// ceiling bar carries one: the volume's visibility rays end at points
// drawn on that face, so a ray that ends exactly there, its interval
// closed, meets the fixture at its end, and rounding decides whether it
// calls the light occluded. Plausible defect: the visibility ray
// ending at the point it draws on the light rather than short of it. The
// oracle is the geometry: the fixture lies wholly at and above the
// light's plane and nothing else stands between the floor and the light,
// so the probes hold what they hold when the light casts no shadow, on
// the portable path and in hardware. The fixture's bounds are exact in
// binary, so its underside lies in the light's plane exactly. The frames
// are deterministic (D-85), so the bound is exact. Before the fix the probes held
// 15–25 % of the unshadowed light on the portable path and 79–82 % in
// hardware.
#[test]
fn a_rectangle_lights_own_fixture_does_not_occlude_its_visibility_rays() {
    let rectangle = |casts_shadow: bool| crate::Light {
        position: Vec3::new(0., 6., 0.),
        shape: crate::LightShape::Rect {
            direction: Vec3::NEG_Y,
            width_axis: Vec3::X,
            width: 4.,
            height: 0.25,
        },
        intensity: 200.,
        range: 30.,
        casts_shadow,
        ..Default::default()
    };
    let fixture = Mat4::from_translation(Vec3::new(0., 6.125, 0.))
        * Mat4::from_scale(Vec3::new(4., 0.25, 0.25));
    let mut occluded = Vec::new();
    for hardware in [false, true] {
        let device = if hardware {
            test_support::ray_tracing_device(|limits| limits)
        } else {
            test_support::device()
        };
        let Some((device, queue)) = device else {
            continue;
        };
        let [shadowed, open] = [true, false].map(|casts_shadow| {
            floor_under(
                &device,
                &queue,
                10.,
                Some((fixture, true)),
                (Some(rectangle(casts_shadow)), None),
                hardware,
            )
        });
        assert!(
            open.iter().all(|&red| red > 0.01),
            "hardware {hardware}: unshadowed {open:?}"
        );
        if shadowed != open {
            occluded.push(format!("hardware {hardware}: {shadowed:?} of {open:?}"));
        }
    }
    assert!(
        occluded.is_empty(),
        "the fixture occluded its own light: {occluded:?}"
    );
}

// A slab whose material casts no directional shadow
// (`Material::casts_directional_shadow` off), as a game's ceiling or shell
// marked so, held over a floor in the sun: the cascades and the ray-traced
// shadow leave the floor sunlit, so a probe hit's visibility ray toward
// the sun passes the slab too (#1004), on the portable walk and in
// hardware. The oracle: the probes facing the floor hold exactly what they
// hold without the slab. The slab is black, the backdrop black and nothing
// but the sun lights the scene, so a probe ray meeting the slab 40 m up
// gathers nothing, as one leaving the scene does. The frames are
// deterministic (D-85), so the comparison is exact. A slab that casts the
// shadow leaves the probes nothing, which shows the sun's rays reach the
// slab; that is geometry, so the portable path alone checks it, and the
// oracle test of the scene rays (scene::rays::hardware_tests) checks the
// hardware stops at it. Plausible defect: the probe hit's sun ray stopping
// at a material that casts no directional shadow (before the fix the
// probes under the slab held nothing).
#[test]
fn a_slab_that_casts_no_sun_shadow_leaves_the_probes_sunlit() {
    let sun = crate::DirectionalLight {
        direction: Vec3::NEG_Y,
        illuminance: 20.,
        shadow: Some(crate::DirectionalShadow::default()),
        angular_diameter: 0.,
        ..Default::default()
    };
    let slab =
        Mat4::from_translation(Vec3::new(0., 40., 0.)) * Mat4::from_scale(Vec3::new(10., 0.2, 10.));
    for hardware in [false, true] {
        let device = if hardware {
            test_support::ray_tracing_device(|limits| limits)
        } else {
            test_support::device()
        };
        let Some((device, queue)) = device else {
            continue;
        };
        let floor =
            |occluder| floor_under(&device, &queue, 5., occluder, (None, Some(sun)), hardware);
        let open = floor(None);
        assert!(
            open.iter().all(|&red| red > 0.01),
            "hardware {hardware}: sunlit {open:?}"
        );
        if !hardware {
            let cast = floor(Some((slab, true)));
            assert!(
                cast.iter().all(|&red| red == 0.),
                "a casting slab let the sun through: {cast:?}"
            );
        }
        assert_eq!(
            floor(Some((slab, false))),
            open,
            "hardware {hardware}: a slab that casts no sun shadow shaded the probes"
        );
    }
}

/// `asset` turned inside out and single-sided: each triangle's winding and
/// each normal reversed, so its faces are seen from within, as a room built
/// to be seen from inside is.
pub(super) fn inward(mut asset: crate::asset::Asset) -> crate::asset::Asset {
    for mesh in &mut asset.meshes {
        for triangle in mesh.indices.chunks_exact_mut(3) {
            triangle.swap(1, 2);
        }
        for vertex in &mut mesh.vertices {
            vertex.normal = vertex.normal.map(|n| -n);
        }
    }
    for material in &mut asset.materials {
        material.double_sided = false;
    }
    asset
}

/// A static instance of `asset`, posed by `pose`.
pub(super) fn add_static(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    asset: crate::asset::Asset,
    pose: Mat4,
) {
    let ids = scene.add_asset(device, queue, asset).unwrap();
    scene
        .add_instance(
            device,
            queue,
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

// A room of black single-sided walls facing inward, under a bright sky,
// with probes inside it and beyond its walls. A probe outside sees the
// walls' backs, which take no light and shorten its depth, so a receiver
// inside weighs it as occluded and takes only the dark room; were the
// probe ray to pass through the walls' backs, the probe would see the
// room's far side as unoccluded and bring the sky in. A receiver near a
// wall and facing it weighs the probes behind it by the wrap weight and
// those beyond the wall by their visibility, so the dark room's probes
// outweigh the sky's, where Wicked's hard backface test and floor tied
// them all (0.35 of the sky). The walls reflect nothing, so no bounce from
// them carries light either way.
#[test]
fn an_inward_facing_room_keeps_the_sky_outside() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut room = inward(test_support::cube());
    room.materials[0].base = [0., 0., 0., 1.];
    room.materials[0].metallic = 0.;
    // Walls at ±3; probes at -4, -2, 0, 2 and 4 on each axis.
    add_static(
        &device,
        &queue,
        &mut scene,
        room,
        Mat4::from_scale(Vec3::splat(6.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::splat(-4.),
                spacing: Vec3::splat(2.),
                probes: [5, 5, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 0., 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    // Inside, 0.3 m from a wall: facing along it, so the probes beyond the
    // wall lie in front of the receiver, and facing it, seen obliquely from
    // inside the room.
    let along = |position, normal| (position, normal, normal);
    let facing =
        |position, normal: Vec3, across: Vec3| (position, normal, normal * 0.5 + across * 0.866);
    let queries = [
        along(Vec3::new(2.7, 0.3, 0.1), Vec3::Y),
        along(Vec3::new(-2.6, 0.2, 1.1), Vec3::Z),
        along(Vec3::new(0.3, 2.7, -0.4), Vec3::X),
        along(Vec3::new(0.4, -2.7, 0.9), Vec3::NEG_Z),
        facing(Vec3::new(2.7, 0.3, 0.1), Vec3::X, Vec3::Z),
        facing(Vec3::new(-2.7, 0.2, 1.1), Vec3::NEG_X, Vec3::NEG_Z),
        facing(Vec3::new(0.3, 2.7, -0.4), Vec3::Y, Vec3::X),
        facing(Vec3::new(0.4, -2.7, 0.9), Vec3::NEG_Y, Vec3::NEG_X),
    ];
    for (query, answer) in queries.iter().zip(irradiance_seen(
        &device,
        &queue,
        &renderer,
        &queries,
        Receiver::Static,
    )) {
        assert_eq!(answer[3], 1., "{query:?}");
        assert!(
            answer[..3].iter().all(|&channel| channel < 0.01),
            "{query:?}: {answer:?}"
        );
    }
}

// A black floor under an open sky of radiance 1: a receiver on it facing
// up takes the whole sky above, irradiance / PI 1, from the probes above
// it. The wrap weight lets the probes below the floor weigh too, which the
// floor hides from the receiver; the self-shadow bias tests visibility
// from above the floor, where those probes are occluded and the probes
// above are not, so the floor does not shadow itself.
#[test]
fn a_floor_under_an_open_sky_takes_all_of_it() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut slab = test_support::cube();
    slab.materials[0].base = [0., 0., 0., 1.];
    slab.materials[0].metallic = 0.;
    // Its top at y = 0; probes at -1, 1 and 3.
    add_static(
        &device,
        &queue,
        &mut scene,
        slab,
        Mat4::from_translation(Vec3::new(0., -0.1, 0.))
            * Mat4::from_scale(Vec3::new(20., 0.2, 20.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., -1., -4.),
                spacing: Vec3::splat(2.),
                probes: [5, 3, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 1.5, 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    let queries: Vec<_> = [
        Vec3::new(0.3, 0., 0.1),
        Vec3::new(-1.3, 0., 1.1),
        Vec3::new(1.7, 0., -0.6),
        Vec3::new(-0.9, 0., -1.8),
    ]
    .into_iter()
    .flat_map(|point| [Vec3::Y, Vec3::new(0.866, 0.5, 0.)].map(|view| (point, Vec3::Y, view)))
    .collect();
    for (query, answer) in queries.iter().zip(irradiance_seen(
        &device,
        &queue,
        &renderer,
        &queries,
        Receiver::Static,
    )) {
        assert!(
            answer[..3].iter().all(|&channel| close(channel, 1., 0.01)),
            "{query:?}: {answer:?}"
        );
    }
}

// A closed room of grey single-sided walls facing inward, under a bright
// sky, holds no light: nothing within it glows, so the probes inside take
// none from their first frame on. Probes beyond its walls see their backs
// and weigh nothing, and the first frame's hits, about which no probe has
// yet been blended, take the volume's zero rather than the sky's fallback,
// which the bounce would otherwise carry about the room for seconds (0.74
// of the sky after three frames).
#[test]
fn a_closed_room_holds_no_light_from_the_sky_beyond_it() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut room = inward(test_support::cube());
    room.materials[0].base = [0.8, 0.8, 0.8, 1.];
    room.materials[0].metallic = 0.;
    // Walls at ±3; probes at -4, -2, 0, 2 and 4 on each axis.
    add_static(
        &device,
        &queue,
        &mut scene,
        room,
        Mat4::from_scale(Vec3::splat(6.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::splat(-4.),
                spacing: Vec3::splat(2.),
                probes: [5, 5, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 0., 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    // Through the room and on its walls, away from its edges.
    let queries = [
        (Vec3::new(0.7, 0.3, 0.1), Vec3::X),
        (Vec3::new(-0.7, 0.2, 1.1), Vec3::NEG_X),
        (Vec3::new(1., -1., 0.5), Vec3::Y),
        (Vec3::new(2.999, 0.3, 0.1), Vec3::NEG_X),
        (Vec3::new(0.3, 2.999, -0.4), Vec3::NEG_Y),
        (Vec3::new(0.4, -2.999, 0.9), Vec3::Y),
    ];
    for (query, answer) in queries.iter().zip(irradiance_seen(
        &device,
        &queue,
        &renderer,
        &along(&queries),
        Receiver::Static,
    )) {
        assert!(
            answer[..3].iter().all(|&channel| channel < 1e-3),
            "{query:?}: {answer:?}"
        );
    }
}

// Plausible defects: the probes record no sky visibility (1 everywhere),
// count hits as sky or weigh the rays otherwise than the irradiance, or the
// sample reads it from another texel than the irradiance's. The oracle is
// the geometry's: from a probe above an infinite ground plane under an open
// sky, the cosine-weighted share of the hemisphere about a direction n that
// lies above the plane is (1 + n.y) / 2, so a receiver just above the floor
// takes 1 facing up, 0.5 facing sideways and 0 facing down. The floor is
// 200 metres across, a metre below the probes above it, so what passes its
// edge is under 0.01 of any texel; the tolerance of 0.05 covers that, the
// rays' quadrature and the octahedral texels' spread about the normal. A
// visibility that is not recorded misses the sideways case by 0.5.
#[test]
fn a_probe_records_the_share_of_its_rays_that_reach_the_sky() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut slab = test_support::cube();
    slab.materials[0].base = [0., 0., 0., 1.];
    slab.materials[0].metallic = 0.;
    // Its top at y = 0; probes at -1, 1 and 3.
    add_static(
        &device,
        &queue,
        &mut scene,
        slab,
        Mat4::from_translation(Vec3::new(0., -0.1, 0.))
            * Mat4::from_scale(Vec3::new(200., 0.2, 200.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., -1., -4.),
                spacing: Vec3::splat(2.),
                probes: [5, 3, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 1.5, 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    let normals = [Vec3::Y, Vec3::X, Vec3::NEG_Z, Vec3::NEG_Y];
    let queries: Vec<_> = [
        Vec3::new(0.3, 0.05, 0.1),
        Vec3::new(-1.3, 0.05, 1.1),
        Vec3::new(1.7, 0.05, -0.6),
    ]
    .into_iter()
    .flat_map(|point| normals.map(|normal| (point, normal)))
    .collect();
    for (query, answer) in queries
        .iter()
        .zip(sky_visibility(&device, &queue, &renderer, &queries))
    {
        assert_eq!(answer[1], 1., "{query:?}: {answer:?}");
        let expected = (1. + query.1.y) / 2.;
        assert!(
            close(answer[0], expected, 0.05),
            "{query:?}: {answer:?}, expected {expected}"
        );
    }
}

// Plausible defects: a probe records sky where its rays hit, or none where
// they all miss; a texel keeps the 1 it starts with though rays reach it.
// The oracle: inside a closed room every ray of every probe hits a wall, so
// the volume's sky visibility is 0 throughout; with no geometry none does,
// and it is 1.
#[test]
fn a_closed_room_records_no_sky_and_an_open_volume_all_of_it() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    for (room, expected) in [(true, 0.), (false, 1.)] {
        let mut scene = Scene::new(&device, &queue);
        let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
        if room {
            add_room(&device, &queue, &mut scene);
        }
        scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
        let mut input = input(Vec3::new(0., 0., 4.));
        input.environment = crate::FrameEnvironment::Map(environment);
        let settings = settings(DynamicGiQuality::High);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            3,
        );
        for (query, answer) in
            queries()
                .iter()
                .zip(sky_visibility(&device, &queue, &renderer, &queries()))
        {
            assert_eq!(answer[1], 1., "room {room}, {query:?}: {answer:?}");
            assert!(
                close(answer[0], expected, 1e-3),
                "room {room}, {query:?}: {answer:?}"
            );
        }
    }
}

// Probes inside a closed box see only its faces' backs, every one of their
// fixed rays meeting one, so the first frame classifies them inactive and
// from then on each traces the fewest rays and its fixed rays on its turns,
// where a probe whose light has only just started traces many. Each probe
// here, 5 to 8 spacings from the camera, takes its turn within
// DDGI_PERIOD_MAX (8) frames.
#[test]
fn probes_inside_closed_geometry_trace_the_fewest_rays() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut solid = test_support::cube();
    solid.materials[0].double_sided = false;
    add_static(
        &device,
        &queue,
        &mut scene,
        solid,
        Mat4::from_scale(Vec3::splat(4.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::splat(-1.),
                spacing: Vec3::ONE,
                probes: [3, 3, 3],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 0., 6.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut rays = || {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        renderer
            .test_dynamic_gi()
            .test_probe_rays(&device, &queue, 0)
    };
    let start = rays();
    assert!(
        start.iter().all(|&rays| rays >= STARTING_LEAST),
        "the start: {start:?}"
    );
    let turns = most_over_turns(&mut rays);
    assert_eq!(turns, vec![SETTLED; 27], "inactive");
}

/// The rays each probe traced beside its fixed rays on any of the next
/// `PERIOD` frames: every probe's turns there, as `rays` reports each
/// frame's.
fn most_over_turns(rays: &mut dyn FnMut() -> Vec<u32>) -> Vec<u32> {
    (0..PERIOD).fold(Vec::new(), |most: Vec<u32>, _| {
        let frame = rays();
        if most.is_empty() {
            return frame;
        }
        most.iter().zip(frame).map(|(a, b)| (*a).max(b)).collect()
    })
}

// Probes 2 m beyond the walls of a room of single-sided walls facing inward
// see about a quarter of the walls' backs, near the threshold of their
// class, and lie far enough from every face that none moves them. Their
// fixed rays meet the same faces every cycle, so while nothing moves each
// probe's share, and so its class, holds still, from its second turn,
// which traces all of them, through every cycle of its turns after: where
// the share of its rotated rays would wander across the threshold, and its
// first turn's rotated rays, as few as 32 for a far probe, classed it
// otherwise until its first whole cycle ended.
#[test]
fn a_probes_class_holds_still_while_what_it_sees_does() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut room = inward(test_support::cube());
    room.materials[0].base = [0., 0., 0., 1.];
    room.materials[0].metallic = 0.;
    add_static(
        &device,
        &queue,
        &mut scene,
        room,
        Mat4::from_scale(Vec3::splat(6.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::splat(-5.),
                spacing: Vec3::splat(2.5),
                probes: [5, 5, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 0., 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    // The first frame starts every probe, and each takes its second turn
    // within the PERIOD frames after.
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1 + PERIOD,
    );
    let first = renderer
        .test_dynamic_gi()
        .test_backface_shares(&device, &queue, 0);
    // Each probe's cycles of 8 turns, at most 8 frames apart while the
    // frame's budget holds every request (DDGI_FIXED_CYCLE,
    // DDGI_PERIOD_MAX), end within 64 frames.
    for _ in 0..104 {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        let shares = renderer
            .test_dynamic_gi()
            .test_backface_shares(&device, &queue, 0);
        assert_eq!(shares, first);
    }
    // Several of them lie about the threshold.
    let near = first.iter().filter(|&&share| (share - 0.25).abs() < 0.05);
    assert!(near.count() >= 4, "{first:?}");
}

// The lattice of the relocation tests: probe 0 at the origin, the others 2 m
// away along each axis.
const PLATE_VOLUME: DynamicGiVolume = DynamicGiVolume {
    origin: Vec3::ZERO,
    spacing: Vec3::splat(2.),
    probes: [2, 2, 2],
};
// The depth under which Wicked's relocation pushes a probe from what a ray
// met: DDGI_KEEP_DISTANCE (0.1, ShaderInterop_DDGI.h 11) of its
// max_distance, 1.5 spacings (ddgi_updateCS.hlsl 136-139).
const KEEP: f32 = 0.1 * 1.5 * 2.;
// How far a back face reaches to push a probe: Wicked's trace counts a back
// face's depth at 0.9 of its distance (ddgi_raytraceCS.hlsl 321) and its
// update takes 0.01 from every depth (ddgi_updateCS.hlsl 129), so a back
// face pushes while 0.9 d - 0.01 < KEEP.
const BACK_FACE_REACH: f32 = (KEEP + 0.01) / 0.9;

// Centre each probe in its own mirrored unit cube, beyond relocation
// reach. Every ray meets a back face. Check the second turn, when the
// fixed rays join the sphere rays, before blending can hide a wrong depth.
#[test]
fn fixed_and_sphere_rays_store_the_back_face_depth_for_each_side_policy() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let settings = settings(DynamicGiQuality::Low);
    let input = input(Vec3::ZERO);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    for (double_sided, scale) in [(false, 0.2), (true, 0.9)] {
        let mut scene = Scene::new(&device, &queue);
        let mut cube = test_support::cube();
        cube.materials[0].double_sided = double_sided;
        let model = scene.add_asset(&device, &queue, cube).unwrap().model;
        for i in 0..8 {
            let centre = Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32) * 2.;
            let mut state = InstanceState::new(model);
            state.pose = Mat4::from_translation(centre) * Mat4::from_scale(Vec3::new(-1., 1., 1.));
            scene
                .add_instance(&device, &queue, state, Mobility::Static)
                .unwrap();
        }
        scene
            .set_dynamic_gi_volumes(&device, &[PLATE_VOLUME])
            .unwrap();
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            2,
        );
        let gi = renderer.test_dynamic_gi();
        let traced = gi.test_traced_rays(&device, &queue, 0);
        let sphere = gi.test_probe_rays(&device, &queue, 0).iter().sum::<u32>();
        assert!(
            traced > sphere && sphere > 0,
            "{traced} rays, {sphere} sphere"
        );
        let results = gi.test_volume(0).unwrap().rays.results.texture();
        let bytes = test_support::read(&device, &queue, results, 16);
        for ray in bytes.chunks_exact(16).take(traced as usize) {
            let half = |at: usize| test_support::half(&ray[at..at + 2]);
            let direction = Vec3::from_array([0, 2, 4].map(half));
            // The largest component reaches its plane at ±0.5 first.
            let distance = 0.5 / direction.abs().max_element();
            let depth = half(6);
            // Both direction and depth have rounded to half precision.
            assert!(
                close(depth, scale * distance, 0.001),
                "double sided {double_sided}, direction {direction}, distance {distance}, depth {depth}"
            );
        }
    }
}

/// A black single-sided plate `half` metres to each side of the +X axis
/// and 2 cm thick, built to be seen from within, so each of its faces is a
/// back face from outside; the face toward probe 0 of `PLATE_VOLUME` lies
/// `distance` metres from it. Nothing else is in the scene, and no light.
fn behind_a_plate(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    distance: f32,
    half: f32,
) -> (Scene, FrameInput) {
    let mut scene = Scene::new(device, queue);
    let mut plate = inward(test_support::cube());
    plate.materials[0].base = [0., 0., 0., 1.];
    plate.materials[0].metallic = 0.;
    add_static(
        device,
        queue,
        &mut scene,
        plate,
        Mat4::from_translation(Vec3::new(distance + 0.01, 0., 0.))
            * Mat4::from_scale(Vec3::new(0.02, 2. * half, 2. * half)),
    );
    scene
        .set_dynamic_gi_volumes(device, &[PLATE_VOLUME])
        .unwrap();
    // Half a spacing from probe 0, so it takes a turn every frame, its
    // first with the tier's most rays.
    (scene, input(Vec3::new(0., 0., 1.)))
}

/// Each probe's offset from rest, in metres.
fn offsets(device: &wgpu::Device, queue: &wgpu::Queue, renderer: &TestRenderer) -> Vec<Vec3> {
    renderer
        .test_dynamic_gi()
        .test_offsets(device, queue, 0)
        .into_iter()
        .map(|offset| Vec3::from(offset) * PLATE_VOLUME.spacing * 0.5)
        .collect()
}

// Relocation keeps Wicked's rule (G-8), so a back face moves a probe only
// from within Wicked's reach, 0.344 m (0.172 spacings) here. A plate's back
// 0.36 m from probe 0 and 0.324 m to each side fills 0.15 of its sphere (a
// square of half side a at distance d subtends 4 asin(a²/(a² + d²))
// steradians), so the probe stays active (G-9); every other probe is 1.4 m
// or more from the plate. No ray's depth is under KEEP, so no probe moves,
// on its first turn or any after. Plausible defect: the relocation taking
// a back face at the fifth of its distance the depth map holds, which
// reaches 1.55 m (0.775 spacings) and pushed probe 0 by 0.07 m on its first
// turn (#954).
#[test]
fn a_back_face_beyond_wickeds_reach_moves_no_probe() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut scene, input) = behind_a_plate(&device, &queue, 0.36, 0.324);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    for frame in 0..=PERIOD {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        if frame == 0 {
            let rays = renderer
                .test_dynamic_gi()
                .test_probe_rays(&device, &queue, 0);
            assert_eq!(rays[0], MOST_RAYS, "probe 0's first turn");
            let share = renderer
                .test_dynamic_gi()
                .test_backface_shares(&device, &queue, 0)[0];
            assert!((0.1..=0.2).contains(&share), "back faces: {share}");
        }
        assert_eq!(
            offsets(&device, &queue, &renderer),
            vec![Vec3::ZERO; 8],
            "frame {frame}"
        );
    }
}

// Within Wicked's reach a back face pushes its probe as Wicked's does. A
// ray at angle θ from the plate's normal meets a plate d away at d / cos θ,
// which Wicked's depth takes as 0.9 d / cos θ - 0.01 and pushes the probe
// back along the ray by KEEP less that depth while it is positive: for
// cos θ above c = 0.9 d / (KEEP + 0.01). Along the normal a ray pushes
// (KEEP + 0.01) cos θ - 0.9 d, the components across it cancel, and n rays
// spread evenly over the sphere are n / 4π a steradian, so the cap's rays
// push by n/2 ∫ from c to 1 of ((KEEP + 0.01) x - 0.9 d) dx
// = n/2 ((KEEP + 0.01)(1 - c²)/2 - 0.9 d (1 - c)), of which the first turn's
// offset takes 4 / max(n, 16) (G-8, D-197). The plate's back 0.3 m (0.15 spacings) from
// probe 0 and 0.25 m to each side holds that cap (0.17 m to each side at
// c = 0.871) and fills 0.13 of the probe's sphere, so the probe stays
// active (G-9). The tolerance of a tenth is for the quadrature of the 16
// or so of the 256 rays in the cap, whose push falls to nothing at its
// edge. And the probe never comes to lie beyond the reach, where nothing
// pushes it. Plausible defects: a back face taken at the fifth of its
// distance the depth map holds, which pushed 21 times as far on the first
// turn and past the reach (#954); at its whole distance, which pushes a
// sixteenth as far; the 0.01 dropped, which pushes 0.58 as far; or a pull
// toward the plate.
#[test]
fn a_back_face_within_wickeds_reach_pushes_its_probe_as_wickeds_does() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let distance = 0.3;
    let (mut scene, input) = behind_a_plate(&device, &queue, distance, 0.25);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    for frame in 0..=PERIOD {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        let offset = offsets(&device, &queue, &renderer)[0];
        if frame == 0 {
            let rays = renderer
                .test_dynamic_gi()
                .test_probe_rays(&device, &queue, 0)[0];
            assert_eq!(rays, MOST_RAYS, "probe 0's first turn");
            let share = renderer
                .test_dynamic_gi()
                .test_backface_shares(&device, &queue, 0)[0];
            assert!((0.1..=0.2).contains(&share), "back faces: {share}");
            let cap = 0.9 * distance / (KEEP + 0.01);
            let push = rays as f32 / 2.
                * ((KEEP + 0.01) * (1. - cap * cap) / 2. - 0.9 * distance * (1. - cap));
            let expected = (4. / rays.max(16) as f32) * push;
            assert!(
                close(-offset.x, expected, 0.1 * expected),
                "pushed {offset:?}, expected {expected} along -X"
            );
            assert!(
                offset.y.abs().max(offset.z.abs()) <= 0.1 * expected,
                "pushed {offset:?} across the plate's normal"
            );
        }
        assert!(
            offset.x <= 0. && distance - offset.x <= BACK_FACE_REACH + 1e-3,
            "frame {frame}: {offset:?}"
        );
    }
}

// A room of black single-sided walls facing inward, under a bright sky. A
// probe diagonally beyond its edge or corner sees few of the walls' backs,
// so it passes the first phase of its class, but it holds no surface in its
// cell: dormant, it lights no static receiver, so a receiver on a wall
// within a tenth of a metre of another, or facing its wall head-on within
// the self-shadow bias, takes nothing from beyond the walls, from the first
// frame's class and from the fixed rays' alike.
#[test]
fn a_static_receiver_by_a_rooms_edge_takes_nothing_from_beyond_its_walls() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [1.; 3]);
    let mut room = inward(test_support::cube());
    room.materials[0].base = [0., 0., 0., 1.];
    room.materials[0].metallic = 0.;
    // Walls at ±3; probes at -4, -2, 0, 2 and 4 on each axis.
    add_static(
        &device,
        &queue,
        &mut scene,
        room,
        Mat4::from_scale(Vec3::splat(6.)),
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::splat(-4.),
                spacing: Vec3::splat(2.),
                probes: [5, 5, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 0., 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let queries = [
        // On a wall, by an edge or a corner.
        (Vec3::new(2.999, 2.8, 0.1), Vec3::NEG_X),
        (Vec3::new(2.9, 2.999, -1.3), Vec3::NEG_Y),
        (Vec3::new(-2.999, -2.9, 2.9), Vec3::X),
        (Vec3::new(1.1, -2.999, 2.95), Vec3::Y),
        // 0.3 m from a wall, facing it.
        (Vec3::new(2.7, 0.3, 0.1), Vec3::X),
        (Vec3::new(-2.7, 0.2, 1.1), Vec3::NEG_X),
        (Vec3::new(0.3, 2.7, -0.4), Vec3::Y),
        (Vec3::new(0.4, -2.7, 0.9), Vec3::NEG_Y),
    ];
    for frames in [3, 60] {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            frames,
        );
        for (query, answer) in queries.iter().zip(irradiance_seen(
            &device,
            &queue,
            &renderer,
            &along(&queries),
            Receiver::Static,
        )) {
            assert!(
                answer[..3].iter().all(|&channel| channel < 1e-3),
                "{query:?} after {frames} frames: {answer:?}"
            );
        }
    }
}

// Under an open sky, with nothing near them, every probe is dormant: no
// static receiver takes it, but a moving instance that appears among them
// is lit by them from its first frame, the sky's radiance at its top.
#[test]
fn a_moving_instance_in_open_space_is_lit_from_its_first_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        30,
    );
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(Vec3::new(0.3, -0.2, 0.4)),
        Mobility::Moving,
        |material| {
            material.base = [0.5, 0.5, 0.5, 1.];
            material.metallic = 0.;
        },
    );
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    let top = [(Vec3::new(0.3, 0.301, 0.4), Vec3::Y)];
    let moving = irradiance_seen(&device, &queue, &renderer, &along(&top), Receiver::Moving);
    assert!(
        moving[0][3] == 1. && close(moving[0][0], 0.5, 0.005),
        "{moving:?}"
    );
    // A static receiver there would take nothing of them.
    let fixed = irradiance_seen(&device, &queue, &renderer, &along(&top), Receiver::Static);
    assert_eq!(fixed[0][3], 0., "{fixed:?}");
}

// Under an open sky every probe is dormant, so once started each traces the
// fewest rays and its fixed rays; but the probes whose cells a moving
// instance reaches into trace as active ones, where its light changes, here
// a box the rays do not see, so it gives them no surface of its own.
#[test]
fn dormant_probes_trace_the_fewest_rays_but_about_a_moving_instance() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let second_frame = |moving: bool| {
        let mut scene = Scene::new(&device, &queue);
        let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
        if moving {
            let ids = scene
                .add_asset(&device, &queue, test_support::cube())
                .unwrap();
            scene
                .add_instance(
                    &device,
                    &queue,
                    InstanceState {
                        model: ids.model,
                        pose: Mat4::IDENTITY,
                        visible: true,
                        capture_visible: false,
                    },
                    Mobility::Moving,
                )
                .unwrap();
        }
        // Probes at -4, -2, 0, 2 and 4: the box's bounds reach into the
        // cells of the 27 at -2, 0 and 2.
        scene
            .set_dynamic_gi_volumes(
                &device,
                &[DynamicGiVolume {
                    origin: Vec3::splat(-4.),
                    spacing: Vec3::splat(2.),
                    probes: [5, 5, 5],
                }],
            )
            .unwrap();
        let mut input = input(Vec3::new(0., 0., 10.));
        input.environment = crate::FrameEnvironment::Map(environment);
        let settings = settings(DynamicGiQuality::High);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let mut rays = || {
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            renderer
                .test_dynamic_gi()
                .test_probe_rays(&device, &queue, 0)
        };
        let start = rays();
        assert!(
            start.iter().all(|&rays| rays >= STARTING_LEAST),
            "the start: {start:?}"
        );
        most_over_turns(&mut rays)
    };
    let open = second_frame(false);
    assert_eq!(open, vec![SETTLED; 125], "dormant");
    // Just started, their light is far from settled, so each about the box
    // traces many on its turn, with its fixed rays at least four times a
    // settled probe's; the others the fewest.
    let about = second_frame(true);
    for (index, rays) in about.into_iter().enumerate() {
        let lattice = [index % 5, index / 5 % 5, index / 25];
        if lattice.iter().all(|at| (1..=3).contains(at)) {
            assert!(
                rays + FIXED_RAYS >= 4 * (SETTLED + FIXED_RAYS),
                "probe {index}: {rays}"
            );
        } else {
            assert_eq!(rays, SETTLED, "probe {index}");
        }
    }
}

/// An open floor under a sky and a sun that casts shadows, whose cascades
/// follow the camera, a box on the floor and probes 2 m apart above it: a
/// scene whose volume converges in a few seconds.
fn floor_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (Scene, FrameInput, (crate::InstanceId, InstanceState)) {
    let mut scene = Scene::new(device, queue);
    let environment = uniform_environment(device, queue, &mut scene, [0.5; 3]);
    add_cube(
        device,
        queue,
        &mut scene,
        Mat4::from_translation(Vec3::new(0., -3.5, 0.)) * Mat4::from_scale(Vec3::new(30., 1., 30.)),
        Mobility::Static,
        |material| {
            material.base = [0.5, 0.5, 0.5, 1.];
            material.metallic = 0.;
        },
    );
    let mut cube = test_support::cube();
    cube.materials[0].base = [0.6, 0.2, 0.2, 1.];
    cube.materials[0].metallic = 0.;
    let model = scene.add_asset(device, queue, cube).unwrap().model;
    let state = InstanceState {
        model,
        pose: Mat4::from_translation(Vec3::new(1., -2.5, 0.)),
        visible: true,
        capture_visible: true,
    };
    let instance = scene
        .add_instance(device, queue, state, Mobility::MovingStructure)
        .unwrap();
    // Probes at y = -2, 0, 2 and 4.
    scene
        .set_dynamic_gi_volumes(
            device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., -2., -4.),
                spacing: Vec3::splat(2.),
                probes: [5, 4, 5],
            }],
        )
        .unwrap();
    let mut input = input(Vec3::new(0., 0.5, 3.5));
    input.environment = crate::FrameEnvironment::Map(environment);
    input.directional_lights[0] = Some(crate::DirectionalLight {
        direction: Vec3::new(0.3, -1., 0.2),
        illuminance: 3.,
        shadow: Some(crate::DirectionalShadow::default()),
        ..Default::default()
    });
    (scene, input, (instance, state))
}

// Compare the committed probe atlas against the same game clock run as
// ordinary one-sample frames, including the transition out of preview.
#[test]
fn capture_warmup_preserves_probe_progress_and_restores_output() {
    use crate::{CaptureRequest, CaptureSession, WarmupError};
    use pollster::block_on;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let preview = [32, 32];
    let make = |size| {
        let (scene, input, _) = floor_scene(&device, &queue);
        let session = CaptureSession::new(
            &device,
            &queue,
            scene,
            gbuffer::COLOR,
            size,
            &settings(DynamicGiQuality::High),
        )
        .unwrap();
        (session, input)
    };
    let probes =
        |session: &CaptureSession| test_support::read(&device, &queue, session.test_probes(), 8);
    let output = crate::view::targets::target(&device, "record", SIZE, gbuffer::COLOR);
    let (mut session, input) = make(SIZE);
    let record = |session: &mut CaptureSession| {
        let frame = block_on(session.capture(
            CaptureRequest::still(0, 0., std::num::NonZeroU16::MIN),
            &output,
            None,
            |_, _| Ok::<_, ()>(input),
        ))
        .unwrap()
        .read_hdr()
        .unwrap();
        assert_eq!([frame.width, frame.height], SIZE);
    };
    block_on(session.warmup(&[], [0, 0], |_, _| Err("unexpected step"))).unwrap();
    assert!(matches!(
        block_on(session.warmup(&[0.], [0, 32], |_, _| Err("unexpected step"))),
        Err(WarmupError::InvalidSize(_))
    ));
    let oversized = device.limits().max_texture_dimension_2d + 1;
    assert!(matches!(
        block_on(session.warmup(&[0.], [oversized, 32], |_, _| Err("unexpected step"))),
        Err(WarmupError::InvalidSize(_))
    ));
    let times = [0., 0.02, 0.04];
    let mut observed = Vec::new();
    block_on(session.warmup(&times, preview, |_, sample| {
        observed.push(sample.seconds);
        Ok::<_, ()>(input)
    }))
    .unwrap();
    assert_eq!(observed, times);
    let (mut reference, reference_input) = make(preview);
    let scratch = crate::view::targets::target(&device, "reference", preview, gbuffer::COLOR);
    for (i, seconds) in times.into_iter().enumerate() {
        let step = CaptureRequest::still(i as u64, seconds, std::num::NonZeroU16::MIN);
        block_on(reference.capture(step, &scratch, None, |_, _| Ok::<_, ()>(reference_input)))
            .unwrap();
        if i == 0 {
            assert!(
                probes(&reference) != probes(&session),
                "warmup stopped after one step"
            );
        }
    }
    assert!(
        probes(&reference) == probes(&session),
        "warmup lost probe updates"
    );
    record(&mut session);
    let result = block_on(session.warmup(&[1., 2.], preview, |_, sample| {
        if sample.seconds == 2. {
            Err("stop")
        } else {
            Ok(input)
        }
    }));
    assert!(matches!(result, Err(WarmupError::Evaluate("stop"))));
    record(&mut session);
}

// An intermediate submission overwrites a warmed stack in place. The
// aborted flash must leave the retry with the same probe texture and HDR
// pixels as an uninterrupted capture starting with fresh probes (F-18).
#[test]
fn cancelled_capture_restarts_warmed_probes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let output = crate::view::targets::target(&device, "capture GI", SIZE, gbuffer::COLOR);
    let request = crate::CaptureRequest::still(0, 0., 2.try_into().unwrap());
    let take = |interrupt| {
        let (scene, input, _) = floor_scene(&device, &queue);
        let mut session = crate::CaptureSession::new(
            &device,
            &queue,
            scene,
            gbuffer::COLOR,
            SIZE,
            &settings(DynamicGiQuality::High),
        )
        .unwrap();
        let probes = |session: &crate::CaptureSession| {
            test_support::read(&device, &queue, session.test_probes(), 8)
        };
        if interrupt {
            for _ in 0..3 {
                pollster::block_on(
                    session.capture(request, &output, None, |_, _| Ok::<_, ()>(input)),
                )
                .unwrap();
            }
            let before = probes(&session);
            let mut flash = input;
            flash.directional_lights[0].as_mut().unwrap().illuminance = 1000.;
            let result =
                pollster::block_on(session.capture(request, &output, None, |_, sample| {
                    if sample.index == 0 {
                        Ok(flash)
                    } else {
                        Err(())
                    }
                }));
            assert!(result.is_err());
            assert!(before.iter().any(|&v| v != 0));
        }
        let frame =
            pollster::block_on(session.capture(request, &output, None, |_, _| Ok::<_, ()>(input)))
                .unwrap();
        (frame.read_hdr().unwrap().rgb, probes(&session))
    };
    let (image, probes) = take(false);
    let (retry, resumed) = take(true);
    assert!(probes == resumed, "aborted probe work survived the retry");
    assert!(image == retry, "the aborted flash changed the retry");
}

// Geometry stays still. Only the sun can illuminate this floor. A channel
// switch must replace the reflected light, and dimming a diffuse source
// must scale the bounce even though the surface remains visible.
#[test]
fn reflected_light_tracks_a_colour_switch_dimming_and_blackout() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut scene, mut input, _) = floor_scene(&device, &queue);
    input.environment = crate::FrameEnvironment::default();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let queries = [-2., 0., 2.].map(|z| (Vec3::new(-2., -2., z), Vec3::NEG_Y));
    let mut bounce = |colour, strength, frames| {
        let sun = input.directional_lights[0].as_mut().unwrap();
        sun.color = colour;
        sun.illuminance = strength;
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            frames,
        );
        let readings = irradiance_seen(
            &device,
            &queue,
            &renderer,
            &along(&queries),
            Receiver::Static,
        );
        readings.iter().map(|v| Vec3::from_slice(v)).sum::<Vec3>() / readings.len() as f32
    };
    let red = bounce([1., 0., 0.], 12., 48);
    let blue = bounce([0., 0., 1.], 12., 6);
    let half = bounce([0., 0., 1.], 6., 6);
    let dark = bounce([0., 0., 1.], 0., 6);
    assert!(
        red.x > 0. && blue.x < red.x * 0.1 && (blue.z - red.x).abs() < red.x * 0.1,
        "colour switch {red:?} -> {blue:?}"
    );
    assert!(
        (half.z - blue.z * 0.5).abs() < blue.z * 0.1,
        "dimming {blue:?} -> {half:?}"
    );
    assert!(
        dark.max_element() < half.z * 0.1,
        "blackout {half:?} -> {dark:?}"
    );
}

/// An edit to a scene or its frame.
type Edit<'a> = dyn Fn(&mut Scene, &mut FrameInput) + 'a;

/// Renders frames of `scene` until one pauses the volume, at most `most`,
/// and returns how many it took.
fn render_until_paused(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
    most: usize,
) -> Option<usize> {
    (1..=most).find(|_| {
        render(device, queue, renderer, scene, input, settings, 1);
        renderer.test_dynamic_gi().test_paused(device, queue, 0)
    })
}

// Once its light has converged (RTXGI's probe variability stops falling),
// a volume traces nothing while what its light follows holds still: its
// light then holds exactly, and a camera that moves, with the sun's
// cascades about it, changes nothing of it.
// Each edit to what it follows starts it again, and it pauses again once
// its light has settled: an instance moved, the sun turned, the hemisphere
// fill and the environment's intensity.
#[test]
fn a_converged_volume_traces_nothing_until_what_its_light_follows_changes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let (mut scene, mut input, (instance, state)) = floor_scene(&device, &queue);
    // Keep the lamp on across the edit. Its intensity alone must wake
    // the stopped volume, without a change to the light list or geometry.
    let lamp = scene
        .add_light(&device, &queue, crate::Light::default())
        .unwrap();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let first = render_until_paused(gpu, &mut renderer, &mut scene, &input, &settings, 400);
    assert!(first.is_some_and(|frames| frames > 32), "{first:?}");
    let queries = [
        (Vec3::new(0.3, -2.9, 0.4), Vec3::Y),
        (Vec3::new(1.51, -2.5, 0.1), Vec3::X),
    ];
    let paused = irradiance(&device, &queue, &renderer, &queries);
    // A receiver sharing the structural blocker's model must leave the
    // same volume paused when it crosses the lit floor.
    let receiver = scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(state.model),
            Mobility::Moving,
        )
        .unwrap();
    for eye in [Vec3::new(2., 1., 3.), Vec3::new(-3., 0., -1.)] {
        input.camera.eye = eye;
        input.camera.view = Mat4::from_translation(-eye);
        scene
            .set_instance(
                &queue,
                receiver,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::new(eye.x, -2.5, 0.)),
                    ..state
                },
            )
            .unwrap();
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            10,
        );
        assert!(
            renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
            "a camera and receiver that move"
        );
        assert_eq!(
            renderer
                .test_dynamic_gi()
                .test_traced_rays(&device, &queue, 0),
            0,
            "a camera and receiver that move"
        );
    }
    assert_eq!(irradiance(&device, &queue, &renderer, &queries), paused);
    let edits: [(&str, &Edit<'_>); 5] = [
        ("a point light brightened", &|scene, _| {
            let mut brighter = *scene.light(lamp).unwrap();
            brighter.intensity *= 4.;
            scene.set_light(&queue, lamp, brighter).unwrap();
        }),
        ("a moving structure changed pose", &|scene, _| {
            let moved = InstanceState {
                pose: Mat4::from_translation(Vec3::new(-1., -2.5, 0.5)),
                ..state
            };
            scene.set_instance(&queue, instance, moved).unwrap();
        }),
        ("the sun's direction", &|_, input| {
            if let Some(sun) = &mut input.directional_lights[0] {
                sun.direction = Vec3::new(-0.4, -1., 0.1);
            }
        }),
        ("the hemisphere fill", &|_, input| {
            input.hemisphere_light.intensity = 0.5;
        }),
        ("the environment's intensity", &|_, input| {
            input.diffuse_environment.intensity = 0.5;
        }),
    ];
    for (edit, apply) in edits {
        apply(&mut scene, &mut input);
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        assert!(
            !renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
            "{edit}"
        );
        let again = render_until_paused(gpu, &mut renderer, &mut scene, &input, &settings, 400);
        assert!(again.is_some(), "{edit}: never paused again");
    }
    // The probe hits' light list without the scene's lights, a diagnostic
    // setting.
    #[cfg(feature = "diagnostics")]
    {
        let mut without = settings;
        without.diagnostics.disable.local_lights = true;
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &without,
            1,
        );
        assert!(
            !renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
            "the scene's lights left out"
        );
    }
}

// The probes on the hardware path (the architecture's Hardware ray
// tracing), on a device with ray queries; reported unsupported, never
// passed, elsewhere. Plausible defects: the trace's pipeline composing the
// portable function set or binding no TLAS on the hardware path, or its
// hits decoded wrongly there, which changes the light it converges to; and
// a deforming instance's deformation not waking a converged volume while
// the hardware path's rays see it, or waking it on the portable path,
// whose rays see no deforming instance. The oracles: the light the
// portable path converges to, which the tests above check, and whether the
// frame after the deformation traces rays. The deforming cube lies sealed
// under the floor, where no probe ray reaches, so both paths' light is
// the same.
#[test]
fn a_deformation_wakes_a_converged_volume_while_the_hardware_path_traces() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let queries = [
        (Vec3::new(0.3, -2.9, 0.4), Vec3::Y),
        (Vec3::new(1.51, -2.5, 0.1), Vec3::X),
        (Vec3::new(-2., 1., 0.5), Vec3::NEG_Y),
    ];
    let mut light = Vec::new();
    for hardware in [false, true] {
        let (mut scene, input, _) = floor_scene(&device, &queue);
        let mut cube = test_support::cube();
        cube.meshes[0].deformation.influences = vec![
            crate::deformation::Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.],
            };
            cube.meshes[0].vertices.len()
        ];
        let model = scene.add_asset(&device, &queue, cube).unwrap().model;
        let deforming = scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(Vec3::new(0., -10., 0.)),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::MovingStructure,
            )
            .unwrap();
        let settings = Settings {
            hardware_ray_tracing: hardware,
            ..settings(DynamicGiQuality::High)
        };
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let paused = render_until_paused(gpu, &mut renderer, &mut scene, &input, &settings, 400);
        assert!(paused.is_some(), "hardware {hardware}: never paused");
        assert_eq!(renderer.ray_tracing_in_effect(&settings, &scene), hardware);
        // A candidate program the device fails to compile falls back to
        // the baseline, which would pass these frames unseen.
        assert_eq!(renderer.ray_tracing_error(), None);
        light.push(irradiance(&device, &queue, &renderer, &queries));
        scene
            .set_instance_deformation(
                &queue,
                deforming,
                &[Mat4::from_translation(Vec3::Y * 0.1)],
                &[],
            )
            .unwrap();
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        assert_eq!(
            !renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
            hardware,
            "hardware {hardware}: a deformation wakes the volume"
        );
        if hardware {
            // Re-converge, then replay the identical palette: volume stays paused.
            assert!(
                render_until_paused(gpu, &mut renderer, &mut scene, &input, &settings, 400)
                    .is_some(),
                "hardware volume never re-paused"
            );
            scene
                .set_instance_deformation(
                    &queue,
                    deforming,
                    &[Mat4::from_translation(Vec3::Y * 0.1)],
                    &[],
                )
                .unwrap();
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            assert!(
                renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
                "replaying an identical palette must not wake DDGI"
            );

            // Place a distant deforming instance (> 16 diagonals from eye), let it
            // build and converge, then mutate its pose: the immediate next frame
            // defers the distant BLAS (no wake), and adoption on the following
            // frame wakes the volume even with no further pose edits.
            let distant = scene
                .add_instance(
                    &device,
                    &queue,
                    InstanceState {
                        model,
                        pose: Mat4::from_translation(Vec3::new(0., -60., 0.)),
                        visible: true,
                        capture_visible: true,
                    },
                    Mobility::MovingStructure,
                )
                .unwrap();
            assert!(
                render_until_paused(gpu, &mut renderer, &mut scene, &input, &settings, 400)
                    .is_some(),
                "volume with distant deforming instance never paused"
            );
            // First change builds immediately (clock has advanced well past last_built_tick).
            scene
                .set_instance_deformation(
                    &queue,
                    distant,
                    &[Mat4::from_translation(Vec3::Y * 0.2)],
                    &[],
                )
                .unwrap();
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            assert!(
                !renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
                "adopted distant build wakes DDGI"
            );
            // Second change on the very next frame is deferred by distance cadence,
            // then adopted on the subsequent frame once the volume re-checks.
            let rev_before = scene.deformed_ray_revision();
            scene
                .set_instance_deformation(
                    &queue,
                    distant,
                    &[Mat4::from_translation(Vec3::Y * 0.3)],
                    &[],
                )
                .unwrap();
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            assert_eq!(
                scene.deformed_ray_revision(),
                rev_before,
                "deferred distant pose must not advance deformed_ray_revision"
            );
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            assert_ne!(
                scene.deformed_ray_revision(),
                rev_before,
                "adopted distant pose must advance deformed_ray_revision"
            );
        }
    }
    for (portable, hardware) in light[0].iter().zip(&light[1]) {
        for channel in 0..4 {
            assert!(
                close(hardware[channel], portable[channel], 0.02),
                "hardware {hardware:?}, portable {portable:?}"
            );
        }
    }
}

// Under an open sky, with nothing about its probes, a volume's variability
// is nothing from the start; one too large for its first frames to start
// every probe still starts them all before it pauses.
#[test]
fn a_volume_does_not_pause_while_probes_have_yet_to_start() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
    // 4800 probes: at least half the frame's budget starts them.
    let volume = DynamicGiVolume {
        origin: Vec3::new(-19., -11., -19.),
        spacing: Vec3::splat(2.),
        probes: [20, 12, 20],
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
    let mut input = input(Vec3::new(0., 0., 18.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        4800usize.div_ceil(least_started()) + 2,
    );
    // Far from the camera, among the last probes to start.
    let far = [(Vec3::new(-18.3, -10.2, -18.1), Vec3::Y)];
    assert_eq!(irradiance(&device, &queue, &renderer, &far)[0][3], 1.);
}

#[test]
fn distant_dormant_probes_find_a_new_floor_before_pausing() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let centre = Vec3::new(0., 0., -128.);
    let volume = DynamicGiVolume {
        origin: centre + Vec3::new(-3.5, 0.5, -3.5),
        probes: [8, 2, 8],
        spacing: Vec3::ONE,
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
    let mut input = input(Vec3::ZERO);
    input.environment =
        crate::FrameEnvironment::Map(uniform_environment(&device, &queue, &mut scene, [0.5; 3]));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        18,
    );
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(centre - Vec3::Y * 0.5) * Mat4::from_scale(Vec3::new(12., 1., 12.)),
        Mobility::Static,
        |material| material.base = [0., 0., 0., 1.],
    );
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        144,
    );
    let floor = irradiance_seen(
        &device,
        &queue,
        &renderer,
        &[(centre, Vec3::Y, Vec3::Y)],
        Receiver::Static,
    )[0];
    assert!(floor[3] > 0. && floor[0] > 0., "{floor:?}");
}

// A row of probes runs 30 m from the camera over a floor under an even
// sky: the nearest take a turn every frame, the farthest every fifth. Those
// a spacing above the floor are active and surfaced, so their variability
// decides whether the volume has converged; it pauses after a window's
// mean stops falling from the last's, so after two windows at least, and a
// window spans 16 turns of every active probe, as RTXGI's sample's 16
// frames each update every probe. So at the first pause every active probe
// has taken about 32 turns, less one at each window's end, where windows of
// 16 turns of the average probe paused it after about 18 of the farthest's.
#[test]
fn a_volume_pauses_only_once_every_active_probe_has_taken_its_windows_turns() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
    // Its top at y = -1.
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(Vec3::new(0., -1.5, -15.))
            * Mat4::from_scale(Vec3::new(20., 1., 40.)),
        Mobility::Static,
        |material| {
            material.base = [0.5, 0.5, 0.5, 1.];
            material.metallic = 0.;
        },
    );
    // Probes at y = -0.5, within their cells of the floor, and at y = 1.5,
    // with nothing in theirs; from z = -1 to -31.
    let volume = DynamicGiVolume {
        origin: Vec3::new(-1., -0.5, -31.),
        spacing: Vec3::splat(2.),
        probes: [2, 2, 16],
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
    let mut input = input(Vec3::new(0., 0.5, 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let active = |index: usize| (index / 2).is_multiple_of(2);
    let mut turns = vec![0; 64];
    let mut paused = false;
    for _ in 0..1000 {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        if renderer.test_dynamic_gi().test_paused(&device, &queue, 0) {
            paused = true;
            break;
        }
        let rays = renderer
            .test_dynamic_gi()
            .test_probe_rays(&device, &queue, 0);
        for (turns, rays) in turns.iter_mut().zip(rays) {
            *turns += usize::from(rays > 0);
        }
    }
    assert!(paused, "never paused");
    let least = (0..64)
        .filter(|&index| active(index))
        .map(|index| turns[index])
        .min();
    assert!(least >= Some(30), "{turns:?}");
}

// A closed box of single-sided faces turned inward, which glow and hold a
// shadowed light, over a floor, with every probe outside it and nothing
// else lit: the probes' rays meet the box's backs and take nothing from
// within, and the light's visibility rays from the floor meet them too, so
// no probe holds any light.
#[test]
fn a_probe_outside_an_inward_facing_box_takes_nothing_from_inside() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut lamp = inward(test_support::cube());
    lamp.materials[0].base = [0., 0., 0., 1.];
    lamp.materials[0].metallic = 0.;
    lamp.materials[0].emissive = [0.5; 3];
    // The box spans ±1.
    add_static(
        &device,
        &queue,
        &mut scene,
        lamp,
        Mat4::from_scale(Vec3::splat(2.)),
    );
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(Vec3::new(0., -1.6, 0.))
            * Mat4::from_scale(Vec3::new(20., 0.2, 20.)),
        Mobility::Static,
        |material| {
            material.base = [0.5, 0.5, 0.5, 1.];
            material.metallic = 0.;
        },
    );
    scene
        .add_light(
            &device,
            &queue,
            crate::Light {
                intensity: 200.,
                range: 20.,
                casts_shadow: true,
                ..Default::default()
            },
        )
        .unwrap();
    // Probes at -5, -2.5, 0, 2.5 and 5 along x and z, and at -1.2 and 1.3
    // along y, between the floor's top (-1.5) and the box and above it.
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::new(-5., -1.2, -5.),
                spacing: Vec3::new(2.5, 2.5, 2.5),
                probes: [5, 2, 5],
            }],
        )
        .unwrap();
    let input = input(Vec3::new(0., 0., 4.));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    // Outside the box, facing it.
    let queries = [
        (Vec3::new(2., 0.3, 0.4), Vec3::NEG_X),
        (Vec3::new(0.2, -1.15, 0.3), Vec3::Y),
        (Vec3::new(0.3, 1.25, -0.2), Vec3::NEG_Y),
        (Vec3::new(-0.4, 0.1, -2.2), Vec3::Z),
    ];
    for (query, answer) in queries
        .iter()
        .zip(irradiance(&device, &queue, &renderer, &queries))
    {
        assert_eq!(answer[3], 1., "{query:?}");
        assert!(
            answer[..3].iter().all(|&channel| channel < 1e-6),
            "{query:?}: {answer:?}"
        );
    }
}

// The volume's share is whole within its extent and fades to nothing over
// the one spacing past it, along each axis it passes.
#[test]
fn the_volumes_share_fades_over_the_spacing_past_its_extent() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    // The extent is -3..3 on each axis, the spacing 2.
    let points = [
        (Vec3::new(2.9, 0., 0.), 1.),
        (Vec3::new(4., 0., 0.), 0.5),
        (Vec3::new(0., -3.5, 0.), 0.75),
        (Vec3::new(4., 4., 0.), 0.25),
        (Vec3::new(0., 0., 5.5), 0.),
    ];
    let queries: Vec<_> = points.iter().map(|&(point, _)| (point, Vec3::Y)).collect();
    for ((point, share), answer) in points
        .iter()
        .zip(irradiance(&device, &queue, &renderer, &queries))
    {
        assert!(close(answer[3], *share, 1e-5), "{point}: {answer:?}");
    }
}

// Inside a closed room whose black walls emit, a white receiver takes its
// diffuse light from the volume in place of the frame's ambient: the
// hemisphere fill, which the walls hide, changes nothing of it; without the
// volume it takes the fill and nothing of the walls.
#[test]
fn a_receiver_the_volume_lights_takes_it_in_place_of_the_frames_ambient() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    check_room_light((device, queue), Mobility::Moving);
}

fn webgpu_floor_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = test_support::adapter()?;
    Some(
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits::default(),
            required_features: wgpu::Features::empty(),
            ..Default::default()
        }))
        .unwrap(),
    )
}

// Layout validation alone misses a Basic shader that quietly samples no
// probes. At the WebGPU floor, the same enclosed room must light both a
// moving receiver (inline) and a static one (deferred), and go dark with
// GI off. The native adapter may offer more, but this device cannot use it.
#[test]
fn webgpu_floor_receivers_take_indirect_light_from_the_room() {
    let Some(gpu) = webgpu_floor_device() else {
        return;
    };
    check_room_light(gpu.clone(), Mobility::Moving);
    check_room_light(gpu, Mobility::Static);
}

fn check_room_light((device, queue): (wgpu::Device, wgpu::Queue), mobility: Mobility) {
    let mut pixels = Vec::new();
    for (quality, fill) in [
        (DynamicGiQuality::High, 0.),
        (DynamicGiQuality::High, 8.),
        (DynamicGiQuality::Off, 0.),
    ] {
        let mut scene = Scene::new(&device, &queue);
        add_cube(
            &device,
            &queue,
            &mut scene,
            Mat4::from_scale(Vec3::splat(10.)),
            Mobility::Static,
            |material| {
                material.base = [0., 0., 0., 1.];
                material.metallic = 0.;
                material.emissive = [0.4, 0.2, 0.1];
            },
        );
        add_cube(
            &device,
            &queue,
            &mut scene,
            Mat4::IDENTITY,
            mobility,
            |material| {
                material.base = [1.; 4];
                material.metallic = 0.;
                material.roughness = 1.;
            },
        );
        scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
        let mut input = input(Vec3::new(0., 0., 3.));
        input.hemisphere_light = HemisphereLight {
            sky_color: [1.; 3],
            ground_color: [1.; 3],
            intensity: fill,
        };
        let settings = settings(quality);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let output = crate::view::targets::target(&device, "receiver", SIZE, gbuffer::COLOR);
        for _ in 0..3 {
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
        // The receiver's face toward the camera fills the frame's centre.
        let bytes = test_support::read(&device, &queue, output.texture(), 8);
        let at = ((SIZE[1] / 2) * SIZE[0] + SIZE[0] / 2) as usize * 8;
        pixels.push(std::array::from_fn::<f32, 3, _>(|channel| {
            test_support::half(&bytes[at + channel * 2..])
        }));
    }
    let [lit, filled, without] = pixels.try_into().unwrap();
    assert!(lit[0] > 0.2 && lit[0] > lit[2] * 2., "{lit:?}");
    // The first frame's probe hits, about which no probe has yet been
    // blended, take the volume's zero, not the fill, so the probes hold
    // nothing of it; added to the receiver the fill would bring 8 / PI.
    for channel in 0..3 {
        assert!(
            close(filled[channel], lit[channel], lit[channel] * 1e-3),
            "the fill reached a receiver the volume lights: {lit:?}, {filled:?}"
        );
    }
    assert!(without[0] < 1e-3, "{without:?}");
}

/// A volume of 16 by 4 by 24 probes two metres apart: more than a frame
/// starts.
pub(super) const LARGE: DynamicGiVolume = DynamicGiVolume {
    origin: Vec3::new(-15., -3., -31.),
    spacing: Vec3::splat(2.),
    probes: [16, 4, 24],
};
/// The camera's position, within `LARGE`.
pub(super) const EYE: Vec3 = Vec3::new(0., 0., 14.);
/// Near the camera, and at the volume's far corner.
const NEAR: Vec3 = Vec3::new(0.3, 0.2, 12.9);
const FAR: Vec3 = Vec3::new(-14.1, 0.2, -30.3);

/// An open scene of uniform radiance holding `LARGE`, seen from `EYE`.
pub(super) fn large_scene(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, FrameInput) {
    let mut scene = Scene::new(device, queue);
    let environment = uniform_environment(device, queue, &mut scene, [0.5; 3]);
    scene.set_dynamic_gi_volumes(device, &[LARGE]).unwrap();
    let mut input = input(EYE);
    input.environment = crate::FrameEnvironment::Map(environment);
    (scene, input)
}

/// The volume's share at `NEAR` and at `FAR`, displaced by `offset`: 1
/// where a probe about the point has been blended, 0 where none has.
fn shares(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    offset: Vec3,
) -> [f32; 2] {
    let answers = irradiance(
        device,
        queue,
        renderer,
        &[(NEAR + offset, Vec3::Y), (FAR + offset, Vec3::Y)],
    );
    [answers[0][3], answers[1][3]]
}

/// The probes that start a frame at High at least: half the frame's
/// budget's worth at the most rays.
fn least_started() -> usize {
    (BUDGET_PROBES * MOST_RAYS / 2 / STARTING_RAYS) as usize
}

/// The frames that start every probe of `LARGE` at High, with a margin.
fn ramp_frames() -> usize {
    (LARGE.probes.into_iter().product::<u32>() as usize).div_ceil(least_started()) + 2
}

// A restart starts no more probes in a frame than its budget of rays holds
// at the most rays, the nearest visible cells first, where Wicked starts every
// probe in the first frame; a probe not yet started weighs nothing, so a
// receiver among such probes keeps its fallback, until later frames start
// them all.
#[test]
fn a_restart_starts_the_probes_nearest_the_camera_first() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut scene, input) = large_scene(&device, &queue);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    // This view has more visible cells than one frame can start. A
    // probe centred on screen must not wait behind a more distant cell.
    // Nearby offscreen cells can wait until the visible ones start.
    let rays = renderer
        .test_dynamic_gi()
        .test_probe_rays(&device, &queue, 0);
    let traced = renderer
        .test_dynamic_gi()
        .test_traced_rays(&device, &queue, 0);
    assert!(traced <= BUDGET_PROBES * MOST_RAYS, "{traced} rays");
    let position = |index: usize| {
        let [x, y] = [LARGE.probes[0] as usize, LARGE.probes[1] as usize];
        let lattice = Vec3::new(
            (index % x) as f32,
            (index / x % y) as f32,
            (index / (x * y)) as f32,
        );
        LARGE.origin + lattice * LARGE.spacing
    };
    let distance = |index| position(index).distance(EYE);
    let camera = &input.camera;
    let visible = |index| {
        let clip = camera.projection * camera.view * position(index).extend(1.);
        clip.x.abs().max(clip.y.abs()) < clip.w
    };
    let started: Vec<f32> = (0..rays.len())
        .filter(|&index| rays[index] > 0)
        .map(distance)
        .collect();
    let waiting: Vec<f32> = (0..rays.len())
        .filter(|&index| rays[index] == 0 && visible(index))
        .map(distance)
        .collect();
    assert!(
        started.len() >= least_started(),
        "{} started",
        started.len()
    );
    assert!(
        !waiting.is_empty(),
        "fixture must oversubscribe the visible region"
    );
    let farthest = started.iter().copied().fold(0., f32::max);
    let nearest_waiting = waiting.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(
        farthest <= nearest_waiting + LARGE.spacing.x,
        "started out to {farthest} m, waiting from {nearest_waiting} m"
    );
    assert_eq!(shares(&device, &queue, &renderer, Vec3::ZERO), [1., 0.]);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        ramp_frames(),
    );
    assert_eq!(shares(&device, &queue, &renderer, Vec3::ZERO), [1., 1.]);
}

// Once started, the probes continue through a camera cut and a resize,
// which reset the view's history but not theirs, through a frame rendered
// for a scroll that would start them all and abandoned, and through an
// origin between the lattice's points, which they do not follow; another
// placement, of another spacing, another scene and a frame that does not
// run them start them afresh, the far probes not in the first frame.
#[test]
fn the_probes_restart_only_for_another_placement_or_scene_or_a_frame_without_them() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let settings = settings(DynamicGiQuality::High);
    let started = |renderer: &mut TestRenderer, scene: &mut Scene, input: &FrameInput| {
        render(
            &device,
            &queue,
            renderer,
            scene,
            input,
            &settings,
            ramp_frames(),
        );
        assert_eq!(shares(&device, &queue, renderer, Vec3::ZERO), [1., 1.]);
    };
    let restarted =
        |renderer: &TestRenderer| shares(&device, &queue, renderer, Vec3::ZERO)[1] == 0.;
    let (mut scene, input) = large_scene(&device, &queue);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    started(&mut renderer, &mut scene, &input);
    // A camera cut and a resize.
    let mut cut = input;
    cut.camera_cut = true;
    renderer
        .view
        .resize(&device, [SIZE[0] / 2, SIZE[1]], 1., &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &cut,
        &settings,
        1,
    );
    assert!(!restarted(&renderer), "a renderer reset");
    // A frame for the volume scrolled a whole lattice away, every probe of
    // which enters, abandoned, and the volume scrolled back.
    let away = DynamicGiVolume {
        origin: LARGE.origin + Vec3::X * LARGE.spacing.x * LARGE.probes[0] as f32,
        ..LARGE
    };
    scene.set_dynamic_gi_volumes(&device, &[away]).unwrap();
    let output = crate::view::targets::target(&device, "abandoned", SIZE, gbuffer::COLOR);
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
    drop(encoder);
    scene.set_dynamic_gi_volumes(&device, &[LARGE]).unwrap();
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert!(!restarted(&renderer), "an abandoned frame");
    // An origin a quarter spacing off the lattice: the probes stay at the
    // lattice point nearest it.
    let between = DynamicGiVolume {
        origin: LARGE.origin + Vec3::splat(0.5),
        ..LARGE
    };
    scene.set_dynamic_gi_volumes(&device, &[between]).unwrap();
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert!(!restarted(&renderer), "an origin between lattice points");
    // Another placement: another spacing.
    let moved = DynamicGiVolume {
        // Change height without moving the far corner inside the first wave.
        spacing: Vec3::new(2., 2.5, 2.),
        ..LARGE
    };
    scene.set_dynamic_gi_volumes(&device, &[moved]).unwrap();
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert!(restarted(&renderer), "another placement");
    started(&mut renderer, &mut scene, &input);
    // A frame that does not run them.
    let off = self::settings(DynamicGiQuality::Off);
    render(&device, &queue, &mut renderer, &mut scene, &input, &off, 1);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert!(restarted(&renderer), "a frame without them");
    // Another scene with the same placement.
    started(&mut renderer, &mut scene, &input);
    let (mut other, input) = large_scene(&device, &queue);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut other,
        &input,
        &settings,
        1,
    );
    assert!(restarted(&renderer), "another scene");
}

// A stack is refused whole, keeping the installed one, unless each of its
// volumes is a finite lattice of at least two probes along each axis, a
// positive spacing apart, that fits the device's largest texture, and they
// are at most four, the finest first, each that a coarser one follows of at
// least five probes along each axis.
#[test]
fn the_scene_refuses_a_stack_that_is_not_ordered_or_does_not_fit() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let largest = device.limits().max_texture_dimension_2d;
    for (refused, invalid) in [
        (
            DynamicGiVolume {
                spacing: Vec3::new(1., 0., 1.),
                ..VOLUME
            },
            true,
        ),
        (
            DynamicGiVolume {
                spacing: Vec3::new(1., -1., 1.),
                ..VOLUME
            },
            true,
        ),
        (
            DynamicGiVolume {
                origin: Vec3::new(f32::NAN, 0., 0.),
                ..VOLUME
            },
            true,
        ),
        (
            DynamicGiVolume {
                spacing: Vec3::splat(f32::INFINITY),
                ..VOLUME
            },
            true,
        ),
        (
            DynamicGiVolume {
                probes: [4, 1, 4],
                ..VOLUME
            },
            true,
        ),
        // Each slab of probes is a row of 18-texel depth maps.
        (
            DynamicGiVolume {
                probes: [u32::MAX; 3],
                ..VOLUME
            },
            false,
        ),
        (
            DynamicGiVolume {
                probes: [largest / 18 + 1, 2, 2],
                ..VOLUME
            },
            false,
        ),
    ] {
        let error = scene
            .set_dynamic_gi_volumes(&device, &[refused])
            .unwrap_err();
        assert_eq!(
            matches!(error, crate::SceneError::InvalidDynamicGiVolume),
            invalid,
            "{refused:?}: {error}"
        );
        assert!(
            invalid || matches!(error, crate::SceneError::DeviceLimit),
            "{error}"
        );
        assert_eq!(scene.dynamic_gi_volumes().next(), Some(VOLUME));
    }
    // A volume of five probes an axis, and coarser ones about it.
    let fine = DynamicGiVolume {
        origin: Vec3::splat(-2.),
        spacing: Vec3::ONE,
        probes: [5; 3],
    };
    let coarser = |times: f32| DynamicGiVolume {
        origin: fine.origin * times,
        spacing: fine.spacing * times,
        ..fine
    };
    let stack = [fine, coarser(2.), coarser(4.), coarser(8.)];
    let five = [fine, coarser(2.), coarser(4.), coarser(8.), coarser(16.)];
    // A coarser volume before a finer one, by its longest spacing.
    let unordered = [coarser(2.), fine];
    let longest = [
        DynamicGiVolume {
            spacing: Vec3::new(1., 3., 1.),
            ..fine
        },
        coarser(2.),
    ];
    // Four probes on one axis of a volume a coarser one follows.
    let thin = [
        DynamicGiVolume {
            probes: [5, 4, 5],
            ..fine
        },
        coarser(2.),
    ];
    for refused in [&five[..], &unordered, &longest, &thin] {
        let error = scene.set_dynamic_gi_volumes(&device, refused).unwrap_err();
        assert!(
            matches!(error, crate::SceneError::InvalidDynamicGiVolume),
            "{refused:?}: {error}"
        );
        assert_eq!(scene.dynamic_gi_volumes().collect::<Vec<_>>(), [VOLUME]);
    }
    // One that does not fit, among those that do.
    let error = scene
        .set_dynamic_gi_volumes(
            &device,
            &[
                fine,
                DynamicGiVolume {
                    probes: [largest / 18 + 1, 2, 2],
                    ..coarser(2.)
                },
            ],
        )
        .unwrap_err();
    assert!(matches!(error, crate::SceneError::DeviceLimit), "{error}");
    assert_eq!(scene.dynamic_gi_volumes().collect::<Vec<_>>(), [VOLUME]);
    // Four, the last of any count a lattice has, and volumes of one spacing.
    scene.set_dynamic_gi_volumes(&device, &stack).unwrap();
    assert_eq!(scene.dynamic_gi_volumes().collect::<Vec<_>>(), stack);
    let last_thin = [
        fine,
        DynamicGiVolume {
            probes: [2; 3],
            ..fine
        },
    ];
    scene.set_dynamic_gi_volumes(&device, &last_thin).unwrap();
    assert_eq!(scene.dynamic_gi_volumes().collect::<Vec<_>>(), last_thin);
    scene.set_dynamic_gi_volumes(&device, &[]).unwrap();
    assert_eq!(scene.dynamic_gi_volumes().len(), 0);
}

// In a closed room whose walls emit and reflect half the light reaching
// them, each frame's hits reflect the volume's last frame, damped by 0.95,
// and the walls take it,
// so the volume settles between the walls' emission and the bound
// emission / (1 - 0.95 / 2) of damped reflection without loss elsewhere;
// without the bounce it would hold the emission, and with Wicked df44c3d's
// further division by PI about 1.18 times it.
#[test]
fn the_bounce_carries_light_between_the_walls_damped() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let emission = 0.2;
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_scale(Vec3::splat(6.)),
        Mobility::Static,
        |material| {
            material.base = [0.5, 0.5, 0.5, 1.];
            material.metallic = 0.;
            material.roughness = 1.;
            material.emissive = [emission; 3];
        },
    );
    // Probes half a metre beyond the walls and between them, off every
    // surface, so the volume covers the walls.
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::splat(-3.5),
                spacing: Vec3::splat(7. / 3.),
                probes: [4, 4, 4],
            }],
        )
        .unwrap();
    let input = input(Vec3::new(0., 0., 4.));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    // Each bounce takes a turn of every probe, at most 8 frames apart while
    // the frame's budget holds every request (DDGI_PERIOD_MAX), so the
    // light settles within 8 times the frames it would take were every
    // probe to trace every frame, which 60 were: 480 frames, then it holds.
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        480,
    );
    let bound = emission / (1. - 0.95 * 0.5);
    // On each wall, facing into the room.
    let walls = [
        (Vec3::new(2.99, 0.3, -1.1), Vec3::NEG_X),
        (Vec3::new(-2.99, -0.7, 1.4), Vec3::X),
        (Vec3::new(0.4, 2.99, 0.9), Vec3::NEG_Y),
        (Vec3::new(-1.2, -2.99, -0.3), Vec3::Y),
        (Vec3::new(1.3, -0.2, 2.99), Vec3::NEG_Z),
        (Vec3::new(-0.6, 1.7, -2.99), Vec3::Z),
    ];
    for settled in 0..3 {
        if settled > 0 {
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                60,
            );
        }
        for (query, answer) in walls.iter().zip(irradiance_seen(
            &device,
            &queue,
            &renderer,
            &along(&walls),
            Receiver::Static,
        )) {
            assert!(
                answer[0] > emission * 1.5 && answer[0] < bound,
                "{settled}: {query:?}: {answer:?}"
            );
        }
    }
}

/// A volume of 8 by 2 by 2 probes two metres apart, all of which a frame
/// starts.
const SCROLLED: DynamicGiVolume = DynamicGiVolume {
    origin: Vec3::new(-7., -1., -1.),
    spacing: Vec3::splat(2.),
    probes: [8, 2, 2],
};

// The rays a probe traces beside its fixed rays on its turns once its light
// has settled: the fewest, a bucket (DDGI_RAY_BUCKET_COUNT); and the fixed
// rays it traces on each turn after its first.
pub(super) const SETTLED: u32 = 4;
const FIXED_RAYS: u32 = crate::shading::dynamic_gi::FIXED_RAYS_PER_FRAME;
// The most rays at High, which a probe that starts afresh within a spacing
// of the camera traces, and with its fixed rays; and the fewest a probe that
// starts afresh traces, an eighth of them, as Wicked's farthest surfels
// trace an eighth of its nearest's.
pub(super) const MOST_RAYS: u32 = match DynamicGiQuality::High.rays() {
    Some(rays) => rays,
    None => 0,
};
const STARTING_RAYS: u32 = MOST_RAYS + FIXED_RAYS;
pub(super) const STARTING_LEAST: u32 = MOST_RAYS / 8;
// The frames within which every probe within 128 spacings of the camera
// takes a turn while the frame's budget holds every request
// (DDGI_PERIOD_MAX).
pub(super) const PERIOD: usize = 8;

#[test]
fn repeated_half_spacing_placements_keep_the_same_probe_planes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene.set_dynamic_gi_volumes(&device, &[SCROLLED]).unwrap();
    let tied = DynamicGiVolume {
        origin: SCROLLED.origin + Vec3::new(1., -1., 3.),
        ..SCROLLED
    };
    scene.set_dynamic_gi_volumes(&device, &[tied]).unwrap();
    let first = scene.dynamic_gi_placements();
    scene.set_dynamic_gi_volumes(&device, &[tied]).unwrap();
    assert_eq!(scene.dynamic_gi_placements(), first);
}

// Under an unchanging sky every probe's light settles, so each traces the
// fewest rays on its turns and the volume then pauses; a probe that starts
// afresh traces many, as a restart's do. A scroll by whole spacings
// keeps the probes that stay, so only those of the planes that enter trace
// the most: one plane forward, the planes of two axes at once, and after a
// move of the render origin, in its new frame. An origin between the
// lattice's points moves no probe, which lie at the point nearest it, so the
// settled volume stays paused; another spacing is another placement, and
// every probe starts again.
#[test]
fn a_scroll_starts_only_the_probes_that_enter() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
    scene.set_dynamic_gi_volumes(&device, &[SCROLLED]).unwrap();
    let mut input = input(Vec3::new(0., 0., 6.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    // Installs the volume with its origin at `origin`, renders one frame,
    // and returns how many probes started, whether the others traced the
    // fewest at most, and whether it paused, then lets the light settle
    // again.
    let mut scroll_to = |scene: &mut Scene, input: &FrameInput, origin: Vec3| {
        let volume = DynamicGiVolume { origin, ..SCROLLED };
        scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
        render(&device, &queue, &mut renderer, scene, input, &settings, 1);
        let rays = renderer
            .test_dynamic_gi()
            .test_probe_rays(&device, &queue, 0);
        let paused = renderer.test_dynamic_gi().test_paused(&device, &queue, 0);
        if !paused {
            assert!(
                render_until_paused(
                    (&device, &queue),
                    &mut renderer,
                    scene,
                    input,
                    &settings,
                    200
                )
                .is_some()
            );
        }
        let started = rays.iter().filter(|&&rays| rays >= STARTING_LEAST).count();
        let rest = rays
            .iter()
            .all(|&rays| rays >= STARTING_LEAST || rays <= SETTLED);
        (started, rest, paused)
    };
    let origin = SCROLLED.origin;
    assert_eq!(
        scroll_to(&mut scene, &input, origin),
        (32, true, false),
        "the start"
    );
    // The same placement again changes nothing: the settled volume has
    // paused.
    assert_eq!(
        scroll_to(&mut scene, &input, origin),
        (0, true, true),
        "the settled light"
    );
    // One spacing forward along x, within the lattice's rounding: its last
    // plane of 2 by 2 enters.
    let forward = origin + Vec3::new(2. + 1e-5, 0., 0.);
    assert_eq!(
        scroll_to(&mut scene, &input, forward),
        (4, true, false),
        "one plane"
    );
    // Two spacings back along x and one up along y: x's first two planes
    // and y's last enter, 8 and 16 probes sharing 4.
    let back = forward + Vec3::new(-4., 2., 0.);
    assert_eq!(
        scroll_to(&mut scene, &input, back),
        (20, true, false),
        "two axes"
    );
    // A move of the render origin, then one spacing along z in its frame.
    let to = Vec3::new(1000.5, 0., -3000.25);
    scene.move_origin(&device, &queue, to).unwrap();
    input.camera.eye -= to;
    input.camera.view = Mat4::from_translation(-input.camera.eye);
    let moved = scene.dynamic_gi_volumes().next().unwrap().origin;
    assert_eq!(
        scroll_to(&mut scene, &input, moved),
        (0, true, false),
        "the move itself"
    );
    assert_eq!(
        scroll_to(&mut scene, &input, moved + Vec3::new(0., 0., 2.)),
        (16, true, false),
        "a scroll after the move"
    );
    // A quarter spacing on from there: the same lattice point is nearest.
    let off = moved + Vec3::new(0., 0., 2.5);
    assert_eq!(
        scroll_to(&mut scene, &input, off),
        (0, true, true),
        "an origin between lattice points"
    );
    // Three quarters on, the next point is, and its plane enters.
    assert_eq!(
        scroll_to(&mut scene, &input, moved + Vec3::new(0., 0., 3.5)),
        (16, true, false),
        "the next lattice point"
    );
    // Another spacing.
    let placement = DynamicGiVolume {
        origin: off,
        spacing: SCROLLED.spacing * 1.25,
        ..SCROLLED
    };
    scene.set_dynamic_gi_volumes(&device, &[placement]).unwrap();
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    let rays = renderer
        .test_dynamic_gi()
        .test_probe_rays(&device, &queue, 0);
    assert_eq!(
        rays.iter().filter(|&&rays| rays >= STARTING_LEAST).count(),
        32,
        "another placement"
    );
}

// Above a floor that glows over positive x and is black over negative x,
// under a black sky, the volume's light falls off along x. Scrolled one
// spacing along x, each receiver within the probes that stay takes what it
// took before: the sample finds each probe where the scroll stored it, and
// the probes that stay go on tracing from where they lie.
#[test]
fn a_scroll_keeps_each_probe_where_it_lies() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.; 3]);
    // Its top at y = -1, over x from 0 to 10.
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(Vec3::new(5., -1.5, 0.)) * Mat4::from_scale(Vec3::new(10., 1., 10.)),
        Mobility::Static,
        |material| {
            material.base = [0., 0., 0., 1.];
            material.metallic = 0.;
            material.emissive = [1.; 3];
        },
    );
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(Vec3::new(-5., -1.5, 0.))
            * Mat4::from_scale(Vec3::new(10., 1., 10.)),
        Mobility::Static,
        |material| {
            material.base = [0., 0., 0., 1.];
            material.metallic = 0.;
        },
    );
    let volume = DynamicGiVolume {
        origin: Vec3::new(-4., 0., -1.),
        spacing: Vec3::ONE,
        probes: [8, 2, 3],
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
    let mut input = input(Vec3::new(0., 0.5, 6.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        100,
    );
    // Facing the floor, seen from below, in the cells between the probes
    // at x from -3 to 3, which stay.
    let queries: Vec<_> = (-3..3)
        .map(|x| {
            (
                Vec3::new(x as f32 + 0.5, 0.5, 0.2),
                Vec3::NEG_Y,
                Vec3::NEG_Y,
            )
        })
        .collect();
    let before = irradiance_seen(&device, &queue, &renderer, &queries, Receiver::Static);
    // The light falls off along x, so a probe sampled a spacing from where
    // it lies would show.
    assert!(before[5][0] > before[0][0] * 1.5, "{before:?}");
    let scrolled = DynamicGiVolume {
        origin: volume.origin + Vec3::X,
        ..volume
    };
    scene.set_dynamic_gi_volumes(&device, &[scrolled]).unwrap();
    for frames in [1, 60] {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            frames,
        );
        let after = irradiance_seen(&device, &queue, &renderer, &queries, Receiver::Static);
        for ((query, before), after) in queries.iter().zip(&before).zip(&after) {
            assert!(
                close(after[0], before[0], 0.01 + before[0] * 0.03) && after[3] == 1.,
                "{query:?} after {frames} frames: {before:?}, {after:?}"
            );
        }
    }
}

// A move of the render origin translates the volume with everything else
// and keeps its probes, as installing the placement it then holds does.
#[test]
fn a_render_origin_move_translates_the_volume_and_keeps_its_probes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let settings = settings(DynamicGiQuality::High);
    let (mut scene, mut input) = large_scene(&device, &queue);
    scene
        .set_light_grid(
            &device,
            &queue,
            Some(crate::LightGrid {
                origin: Vec3::splat(-16.),
                cell_size: Vec3::ONE,
                cells: [32; 3],
                step: 0.,
            }),
        )
        .unwrap();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        ramp_frames(),
    );
    let to = Vec3::new(4096.25, -64., -8191.5);
    scene.move_origin(&device, &queue, to).unwrap();
    let moved = scene.dynamic_gi_volumes().next().unwrap();
    assert_eq!(moved.origin, LARGE.origin - to);
    scene.set_dynamic_gi_volumes(&device, &[moved]).unwrap();
    input.camera.eye = EYE - to;
    input.camera.view = Mat4::from_translation(-input.camera.eye);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    // A changed render-local grid origin must not trigger faster blending
    // across the cascade when the world lighting stayed still.
    let stage = renderer.test_dynamic_gi();
    let inputs = stage.committed.as_ref().unwrap().inputs.as_ref().unwrap();
    assert_eq!(inputs.edit_frames, 0, "rebase started a lighting edit");
    assert_eq!(shares(&device, &queue, &renderer, -to), [1., 1.]);
    // The probes light the points they lit, in the new frame.
    let answer = irradiance(
        &device,
        &queue,
        &renderer,
        &[(Vec3::new(1.3, 0.4, 12.1) - to, Vec3::Y)],
    );
    assert!(
        close(answer[0][0], 0.5, 0.005) && answer[0][3] == 1.,
        "{answer:?}"
    );
}

/// The sum of a capture's RGB from inside the emissive room of
/// `a_receiver_the_volume_lights_takes_it_in_place_of_the_frames_ambient`,
/// whose white static box the volume lights.
fn capture_sum(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
) -> f32 {
    let radiance = renderer
        .capture_specular_probe(
            device,
            queue,
            scene,
            input,
            settings,
            Vec3::new(0., 0., 3.),
            64,
        )
        .unwrap();
    let crate::SpecularProbeTexels::Rgba16Float(texels) = radiance.texels else {
        unreachable!("captures return RGBA16F")
    };
    texels
        .chunks_exact(4)
        .flat_map(|texel| texel[..3].to_vec())
        .map(|half| test_support::half(&half.to_le_bytes()))
        .sum()
}

// A probe capture between frames is lit by the probes of the last
// submitted frame, where that frame placed them: a scroll no frame has run,
// and a frame since for it, abandoned, which would have started every probe
// afresh, leave it as it was, and the volume lights the capture's static
// box.
#[test]
fn a_capture_takes_the_submitted_probes_not_an_abandoned_frames() {
    let Some(gpu) = test_support::device() else {
        return;
    };
    check_capture_history(gpu);
}

// Capture uses a separate lit group. A floor-only binding error could give
// its six faces the neutral stand-in even while camera GI works.
#[test]
fn webgpu_floor_capture_uses_the_submitted_indirect_light() {
    let Some(gpu) = webgpu_floor_device() else {
        return;
    };
    check_capture_history(gpu);
}

fn check_capture_history((device, queue): (wgpu::Device, wgpu::Queue)) {
    let mut scene = Scene::new(&device, &queue);
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_scale(Vec3::splat(10.)),
        Mobility::Static,
        |material| {
            material.base = [0., 0., 0., 1.];
            material.metallic = 0.;
            material.emissive = [0.4, 0.2, 0.1];
        },
    );
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::IDENTITY,
        Mobility::Static,
        |material| {
            material.base = [1.; 4];
            material.metallic = 0.;
            material.roughness = 1.;
        },
    );
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let input = input(Vec3::new(0., 0., 3.));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    let submitted = capture_sum(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
    );
    let unlit = {
        let off = self::settings(DynamicGiQuality::Off);
        capture_sum(&device, &queue, &mut renderer, &mut scene, &input, &off)
    };
    assert!(submitted > unlit, "{submitted} {unlit}");
    // Scrolled a whole lattice away, every probe of which enters.
    let away = DynamicGiVolume {
        origin: VOLUME.origin + Vec3::X * VOLUME.spacing.x * VOLUME.probes[0] as f32,
        ..VOLUME
    };
    scene.set_dynamic_gi_volumes(&device, &[away]).unwrap();
    let output = crate::view::targets::target(&device, "abandoned", SIZE, gbuffer::COLOR);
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
    drop(encoder);
    let pending = capture_sum(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
    );
    assert_eq!(pending, submitted, "a scroll no frame has run");
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let after = capture_sum(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
    );
    assert_eq!(after, submitted, "scrolled back");
}

/// The volume's irradiance at `queries()` after three frames inside a closed
/// room ten metres across, its walls `test_support::cube`'s with
/// `material`'s changes, under an environment four times brighter than any
/// wall, with a point light at its centre that casts no shadow when `lamp`.
fn room_probes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    material: impl FnOnce(&mut crate::asset::Material),
    lamp: bool,
) -> Vec<[f32; 4]> {
    let mut scene = Scene::new(device, queue);
    let environment = uniform_environment(device, queue, &mut scene, [4.; 3]);
    add_cube(
        device,
        queue,
        &mut scene,
        Mat4::from_scale(Vec3::splat(10.)),
        Mobility::Static,
        material,
    );
    if lamp {
        scene
            .add_light(
                device,
                queue,
                crate::Light {
                    position: Vec3::ZERO,
                    intensity: 50.,
                    range: 30.,
                    casts_shadow: false,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    scene.set_dynamic_gi_volumes(device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 4.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(device, queue, SIZE, &settings);
    render(
        device,
        queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        3,
    );
    let answers = irradiance(device, queue, &renderer, &queries());
    assert!(answers.iter().all(|answer| answer[3] == 1.), "{answers:?}");
    answers
}

// Two closed rooms share a model. One room represents a fixture with an
// analytic light switched off. Its surfaces must still occlude the brighter
// environment. The unpaired instance alone supplies its own emission.
#[test]
fn a_fixture_override_keeps_the_other_instances_emission() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut cube = test_support::cube();
    cube.materials[0].base = [0., 0., 0., 1.];
    cube.materials[0].metallic = 0.;
    cube.materials[0].emissive = [0.4, 0.2, 0.1];
    let model = scene.add_asset(&device, &queue, cube).unwrap().model;
    let centers = [Vec3::X * -6., Vec3::X * 6.];
    let [paired, _] = centers.map(|center| {
        let mut instance = InstanceState::new(model);
        instance.pose = Mat4::from_translation(center) * Mat4::from_scale(Vec3::splat(10.));
        scene
            .add_instance(&device, &queue, instance, Mobility::Static)
            .unwrap()
    });
    scene
        .set_instance_material_override(
            &queue,
            paired,
            Some(crate::MaterialOverride {
                emits_into_gi: false,
                ..Default::default()
            }),
        )
        .unwrap();
    let volume = DynamicGiVolume {
        origin: Vec3::new(-9., -3., -3.),
        probes: [10, 4, 4],
        ..VOLUME
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();
    let mut input = input(Vec3::new(0., 0., 4.));
    input.environment =
        crate::FrameEnvironment::Map(uniform_environment(&device, &queue, &mut scene, [4.; 3]));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        12,
    );
    let samples = irradiance(&device, &queue, &renderer, &centers.map(|p| (p, Vec3::Y)));
    for (sample, expected) in samples.iter().zip([[0.; 3], [0.4, 0.2, 0.1]]) {
        assert!(sample[3] > 0.99, "missing coverage {sample:?}");
        for (actual, channel) in sample.iter().zip(expected) {
            assert!(
                close(*actual, channel, 0.004),
                "room emission {sample:?}, expected {expected:?}"
            );
        }
    }
}

// A fixture that a scene light stands for keeps its own light out of the
// probes. A probe inside a closed room of walls that give off light sees that
// radiance in every direction, so the volume holds it as its irradiance / PI:
// a lit wall's emission, or an unlit wall's colour. With `emits_into_gi`
// false it holds none of it, and none of the brighter environment outside
// either, so the walls still block the probes' rays. Lit grey walls still
// reflect a lamp's light into the probes as walls that give off none do.
#[test]
fn a_material_that_does_not_emit_into_gi_gives_the_probes_none_of_its_light() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let emission = [0.4, 0.2, 0.1];
    let colour = [0.3, 0.15, 0.6];
    for emits_into_gi in [true, false] {
        let lit = room_probes(
            &device,
            &queue,
            |material| {
                material.base = [0., 0., 0., 1.];
                material.metallic = 0.;
                material.emissive = emission;
                material.emits_into_gi = emits_into_gi;
            },
            false,
        );
        let unlit = room_probes(
            &device,
            &queue,
            |material| {
                material.unlit = true;
                material.base = [colour[0], colour[1], colour[2], 1.];
                material.emits_into_gi = emits_into_gi;
            },
            false,
        );
        for (radiance, answers) in [(emission, lit), (colour, unlit)] {
            for (query, answer) in queries().iter().zip(answers) {
                for channel in 0..3 {
                    let expected = if emits_into_gi { radiance[channel] } else { 0. };
                    assert!(
                        close(answer[channel], expected, radiance[channel] * 0.01),
                        "emits_into_gi {emits_into_gi}, {radiance:?}, {query:?}: {answer:?}"
                    );
                }
            }
        }
    }
    let grey = |material: &mut crate::asset::Material| {
        material.base = [0.5, 0.5, 0.5, 1.];
        material.metallic = 0.;
        material.roughness = 1.;
    };
    let dark = room_probes(&device, &queue, grey, true);
    let kept_out = room_probes(
        &device,
        &queue,
        |material| {
            grey(material);
            material.emissive = emission;
            material.emits_into_gi = false;
        },
        true,
    );
    for ((query, expected), answer) in queries().iter().zip(dark).zip(kept_out) {
        assert!(
            expected[0] > 0.01,
            "{query:?}: the lamp's bounce {expected:?}"
        );
        for channel in 0..3 {
            assert!(
                close(answer[channel], expected[channel], expected[channel] * 0.01),
                "{query:?}: {answer:?} against {expected:?}"
            );
        }
    }
}

// An observed frame's report (`Diagnostics::dynamic_gi`) carries its frame's
// number and what the allocation traced: the rays and fixed rays the
// observation summed over the ray list, which the allocation counted; a
// probe's first turn with no fixed rays, its second with all 32, its next 7
// with none and those after with 4. Readbacks not taken fill after 8 frames; the frames past
// them are skipped and counted in the next report.
#[cfg(feature = "diagnostics")]
#[test]
fn reports_number_their_frames_and_count_those_skipped() {
    let Some((device, queue)) = webgpu_floor_device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let mut settings = settings(DynamicGiQuality::High);
    settings.diagnostics.dynamic_gi = true;
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    // Each probe's turns so far.
    let mut turns = vec![0u32; 64];
    let mut frame = |renderer: &mut TestRenderer, turns: &mut Vec<u32>| {
        render(&device, &queue, renderer, &mut scene, &input, &settings, 1);
        let rays = renderer
            .test_dynamic_gi()
            .test_probe_rays(&device, &queue, 0);
        for (turns, &rays) in turns.iter_mut().zip(&rays) {
            *turns += u32::from(rays > 0);
        }
        rays
    };
    for _ in 0..12 {
        frame(&mut renderer, &mut turns);
    }
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let reports = renderer.take_dynamic_gi_reports(&device);
    let numbers: Vec<_> = reports.iter().map(|r| (r.frame, r.skipped)).collect();
    assert_eq!(numbers, (0..8).map(|frame| (frame, 0)).collect::<Vec<_>>());
    // The first frame starts all 64 probes.
    assert_eq!(
        (reports[0].traced_probes, reports[0].fixed_rays),
        (64, 0),
        "{:?}",
        reports[0]
    );
    let rays = frame(&mut renderer, &mut turns);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let reports = renderer.take_dynamic_gi_reports(&device);
    let [report] = reports[..] else {
        panic!("{reports:?}");
    };
    assert_eq!((report.frame, report.skipped), (12, 4));
    let tracing = rays.iter().filter(|&&rays| rays > 0).count() as u32;
    let fixed: u32 = (0..64)
        .filter(|&probe| rays[probe] > 0)
        .map(|probe| match turns[probe] {
            2 => 32,
            turn if turn > 9 => FIXED_RAYS,
            _ => 0,
        })
        .sum();
    assert!(tracing > 0);
    assert_eq!(
        (
            report.traced_probes,
            report.probes_by_rays.iter().sum::<u32>()
        ),
        (tracing, tracing)
    );
    assert_eq!(report.rays, rays.iter().sum::<u32>());
    assert_eq!(report.fixed_rays, fixed);
    // The empty scene launches a portable query for each probe ray,
    // without visiting a node or casting a lighting ray.
    assert_eq!(
        report.primary,
        crate::diagnostics::RayWork {
            rays: u64::from(rays.iter().sum::<u32>() + fixed),
            portable_queries: u64::from(rays.iter().sum::<u32>() + fixed),
            ..Default::default()
        }
    );
    assert_eq!(report.visibility, crate::diagnostics::RayWork::default());
    assert_eq!(
        report.rays + report.fixed_rays,
        renderer
            .test_dynamic_gi()
            .test_traced_rays(&device, &queue, 0)
    );
}

// A scrolling normal layer must wake GI only when a lit ray hit can
// sample it. Compare consecutive frames with only the clock changed.
#[cfg(feature = "diagnostics")]
#[test]
fn the_clock_changes_the_probes_inputs_only_where_a_surface_moves() {
    use crate::diagnostics::DynamicGiChanges;
    use crate::{AlphaMode, NormalLayer};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    // 180 and 108 whole repeats an hour.
    const MOVING: [NormalLayer; 2] = [
        NormalLayer {
            velocity: [0.05, 0.],
            scale: 1.,
            strength: 1.,
        },
        NormalLayer {
            velocity: [0., 0.03],
            scale: 1.,
            strength: 1.,
        },
    ];
    const STILL: [NormalLayer; 2] = [NormalLayer {
        velocity: [0.; 2],
        scale: 1.,
        strength: 1.,
    }; 2];
    let opaque = AlphaMode::Opaque;
    let blend = AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let cases = [
        ("still layers", STILL, false, opaque, None, false),
        ("unlit moving layers", MOVING, true, opaque, None, false),
        ("blended moving layers", MOVING, false, blend, None, false),
        (
            "ray-visible blended layers",
            MOVING,
            false,
            blend,
            Some(0.5),
            true,
        ),
        ("lit moving layers", MOVING, false, opaque, None, true),
    ];
    let mut settings = settings(DynamicGiQuality::High);
    settings.diagnostics.dynamic_gi = true;
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let changes = cases.map(|(case, layers, unlit, alpha, cutoff, _)| {
        let mut scene = Scene::new(&device, &queue);
        let environment = uniform_environment(&device, &queue, &mut scene, [0.5; 3]);
        let mut cube = test_support::cube();
        let flat = image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 255, 255]));
        cube.images.push(crate::asset::Image::Rgba8(flat));
        let material = &mut cube.materials[0];
        material.normal_texture = Some(crate::asset::MaterialTexture::new(0));
        material.normal_layers = Some(layers);
        material.unlit = unlit;
        material.alpha = alpha;
        let (ids, _) = test_support::add_static(&device, &queue, &mut scene, cube);
        if let Some(cutoff) = cutoff {
            let id = ids.materials[0];
            let mut surface = scene.material(id).unwrap();
            surface.ray_alpha_cutoff = Some(cutoff);
            scene.set_material(&queue, id, surface).unwrap();
        }
        scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
        let mut input = input(Vec3::new(0., 0., 8.));
        input.environment = crate::FrameEnvironment::Map(environment);
        for elapsed_seconds in [0., 1.] {
            input.elapsed_seconds = elapsed_seconds;
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let reports = renderer.take_dynamic_gi_reports(&device);
        let [first, second] = &reports[..] else {
            panic!("{case}: {reports:?}");
        };
        assert!(first.changes.restarted, "{case}: {first:?}");
        (case, second.changes)
    });
    let expected = cases.map(|(case, .., moves)| {
        let changes = DynamicGiChanges {
            frame: moves,
            ..DynamicGiChanges::default()
        };
        (case, changes)
    });
    assert_eq!(changes, expected);
}

// Each view has captured exactly one static sky. With no geometry,
// switching the primary view must wake the shared volume and change its colour.
#[test]
fn sky_layer_primary_view_switch() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let id = scene
        .add_sky_layer(
            "struct SkyLayerParams { rgb:vec4f }
        fn sky_layer(base:vec3f,c:SkyLayerContext,p:SkyLayerParams)->vec3f{return p.rgb.xyz;}",
        )
        .unwrap();
    let [red, blue] = [[1f32, 0., 0., 0.], [0., 0., 1., 0.]].map(|rgb| {
        let mut frame = input(Vec3::new(0., 0., 8.));
        frame.environment = crate::FrameEnvironment::Sky(crate::Sky {
            layer: Some(scene.sky_layer(id, bytemuck::bytes_of(&rgb)).unwrap()),
            aerial_perspective: 0.,
            ..Default::default()
        });
        frame
    });
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut other = crate::View::new(
        &renderer,
        &device,
        &queue,
        gbuffer::COLOR,
        SIZE,
        1.,
        &settings,
    )
    .unwrap();
    for (frame, expected) in [(&red, Vec3::X), (&blue, Vec3::Z), (&red, Vec3::X)] {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            frame,
            &settings,
            1,
        );
        assert!(
            !renderer.test_dynamic_gi().test_paused(&device, &queue, 0),
            "probes asleep under {expected}"
        );
        render_until_paused(
            (&device, &queue),
            &mut renderer,
            &mut scene,
            frame,
            &settings,
            400,
        )
        .expect("sky did not converge");
        // A pause means variability has settled, not that every probe has
        // discarded all history. Both skies have unit total radiance, so
        // blending must preserve it and the new colour must dominate.
        for sample in irradiance(&device, &queue, &renderer, &queries()) {
            let light = Vec3::from_slice(&sample);
            assert!(
                close(light.element_sum(), 1., 0.005) && light.dot(expected) > 0.5,
                "{sample:?} under {expected}"
            );
        }
        std::mem::swap(&mut renderer.view, &mut other);
    }
}

// A GI miss samples the sharp sky only. A sun move invalidates its
// capture once. The remaining fifteen steps filter rough specular alone,
// so treating them as environment changes keeps diffuse response hot.
#[cfg(feature = "diagnostics")]
#[test]
fn a_sky_atlas_refreshing_under_held_lights_changes_the_probes_environment() {
    use crate::diagnostics::DynamicGiChanges;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut settings = settings(DynamicGiQuality::High);
    settings.diagnostics.dynamic_gi = true;
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut input = input(Vec3::new(0., 0., 8.));
    input.environment = crate::FrameEnvironment::Sky(crate::Sky {
        ground_height: -10.,
        ..crate::Sky::default()
    });
    let sun = |elevation: f32| crate::DirectionalLight {
        direction: -Vec3::new(0., elevation.sin(), -elevation.cos()),
        illuminance: 1.,
        ..crate::DirectionalLight::default()
    };
    // Each frame's report, read once the frame completes.
    let mut reports = Vec::new();
    let mut frame = |input: &FrameInput, renderer: &mut TestRenderer, scene: &mut Scene| {
        render(&device, &queue, renderer, scene, input, &settings, 1);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        reports.extend(renderer.take_dynamic_gi_reports(&device));
    };
    // The first frame runs the whole cycle; the second, nothing.
    input.directional_lights[0] = Some(sun(0.5));
    for _ in 0..2 {
        frame(&input, &mut renderer, &mut scene);
    }
    input.directional_lights[0] = Some(sun(0.6));
    for _ in 0..17 {
        frame(&input, &mut renderer, &mut scene);
    }
    // A second edit during filtering changes the camera immediately,
    // but must only wake GI when the new sharp sky actually arrives.
    let shader = "struct SkyLayerParams { gain:f32 }
        fn sky_layer(base:vec3f,c:SkyLayerContext,p:SkyLayerParams)->vec3f {
            return base+vec3f(p.gain);
        }";
    let id = scene.add_sky_layer(shader).unwrap();
    for (gain, frames) in [(1f32, 1), (2., 16)] {
        let crate::FrameEnvironment::Sky(sky) = &mut input.environment else {
            unreachable!()
        };
        sky.layer = Some(scene.sky_layer(id, &gain.to_le_bytes()).unwrap());
        for _ in 0..frames {
            frame(&input, &mut renderer, &mut scene);
        }
    }
    let held = DynamicGiChanges::default();
    let moved = DynamicGiChanges {
        frame: true,
        environment: true,
        ..held
    };
    let changes: Vec<_> = reports[1..].iter().map(|report| report.changes).collect();
    let mut expected = vec![held, moved];
    expected.extend([held; 16]);
    let layer_changed = DynamicGiChanges {
        environment: true,
        ..held
    };
    expected.push(layer_changed);
    expected.extend([held; 15]);
    expected.push(layer_changed);
    assert_eq!(changes, expected);
}

/// `floor_scene` with a point light beside the sun, so a probe hit draws
/// which of the two lights it takes from the trace's random numbers.
pub(super) fn two_lights(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, FrameInput) {
    let (mut scene, input, _) = floor_scene(device, queue);
    scene
        .add_light(
            device,
            queue,
            crate::Light {
                position: Vec3::new(0.75, 2., 2.),
                shape: crate::LightShape::Point {
                    radius: crate::LightShape::DEFAULT_RADIUS,
                },
                intensity: 20.,
                range: 8.,
                casts_shadow: true,
                ..Default::default()
            },
        )
        .unwrap();
    (scene, input)
}

/// Renders `frames` frames of the scene `make` builds on two renderers of
/// one device, each with a scene of its own, returns the rays each probe of
/// the finest volume blended in the first, and requires the two scenes'
/// volumes to hold the same words after each frame, cascade by cascade: the
/// probe texture every view samples, the blends' history, the probes'
/// states, the rays each traced and their results.
pub(super) fn hold_the_same_probes(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    make: fn(&wgpu::Device, &wgpu::Queue) -> (Scene, FrameInput),
    settings: &Settings,
    frames: usize,
) -> Vec<u32> {
    let mut first_rays = Vec::new();
    let mut renderers = [(); 2].map(|()| {
        let (scene, input) = make(device, queue);
        let renderer = TestRenderer::for_test(device, queue, SIZE, settings);
        (scene, input, renderer)
    });
    for frame in 0..frames {
        let [first, second] = renderers.each_mut().map(|(scene, input, renderer)| {
            render(device, queue, renderer, scene, input, settings, 1);
            assert_eq!(
                renderer.ray_tracing_in_effect(settings, scene),
                settings.hardware_ray_tracing
            );
            let stage = renderer.test_dynamic_gi();
            let cascades = 0..crate::DYNAMIC_GI_MAX_CASCADES;
            let state: Vec<_> = cascades
                .flat_map(|cascade| stage.test_state(device, queue, cascade))
                .collect();
            state
        });
        let names = |state: &[(&str, Vec<u32>)]| -> Vec<(String, usize)> {
            state
                .iter()
                .map(|(name, words)| (name.to_string(), words.len()))
                .collect()
        };
        assert!(!first.is_empty(), "frame {frame}: no volume");
        assert_eq!(names(&first), names(&second), "frame {frame}");
        for ((name, first), (_, second)) in first.iter().zip(&second) {
            let differ = first.iter().zip(second).filter(|(a, b)| a != b).count();
            assert_eq!(
                differ, 0,
                "frame {frame}: {differ} words of the {name} differ"
            );
        }
        if frame == 0 {
            first_rays = renderers[0]
                .2
                .test_dynamic_gi()
                .test_probe_rays(device, queue, 0);
        }
    }
    first_rays
}

// Two renderers given the same scene, settings and frames hold the same
// probes, word for word, so they draw the same bytes. A probe hit's light is
// drawn by the trace's random numbers, seeded by the ray's probe and index
// (here between the sun and a point light), and a volume larger than the
// budget's starting probes starts the same ones. (Seeded by the ray's place
// in the frame's list, and the starting probes' room taken first come,
// first served, both followed the order the GPU ran the probes in: about
// 2,000 hits' light and 10 to 30 probes' rays differed on the first frame.)
#[test]
fn two_renderers_given_the_same_frames_hold_the_same_probes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let settings = settings(DynamicGiQuality::Low);
    two_renderers_hold_the_same_probes((&device, &queue), &settings);
}

/// `hold_the_same_probes` over the lit fixture, every probe tracing from
/// the first frame, and the large volume, whose first frame leaves probes
/// waiting to start, so the starting probes' room is contested.
fn two_renderers_hold_the_same_probes(gpu: (&wgpu::Device, &wgpu::Queue), settings: &Settings) {
    let rays = hold_the_same_probes(gpu, two_lights, settings, 6);
    assert!(rays.iter().all(|&rays| rays > 0), "{rays:?}");
    let rays = hold_the_same_probes(gpu, large_scene, settings, 6);
    let started = rays.iter().filter(|&&rays| rays > 0).count();
    assert!(started > 0 && started < rays.len(), "{started} started");
}

// As `two_renderers_given_the_same_frames_hold_the_same_probes`, with the
// probes' rays traced in hardware.
#[test]
fn two_renderers_given_the_same_frames_hold_the_same_probes_tracing_in_hardware() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let settings = Settings {
        hardware_ray_tracing: true,
        ..settings(DynamicGiQuality::Low)
    };
    two_renderers_hold_the_same_probes((&device, &queue), &settings);
}

// A lit room whose floor (y = 0.0) and ceiling (y = 2.25) lie bit-exact on
// DDGI probe planes, backed by 0.24 m outer slabs. Coplanar outgoing primary
// rays escape the single-sided backfaces (D-197) while inward front-face hits
// at t = 0 push Turn-1 relocation inward (G-8), keeping ceiling and floor
// probes active with zero backfaces and preventing transient black discs under
// lattice points and bias-centered sample positions across frames 1..=10.
#[test]
fn coplanar_probes_on_a_backed_surface_relocate_and_light_without_dark_discs() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let bake_box = |mut asset: crate::asset::Asset, min: Vec3, max: Vec3| {
        for vertex in &mut asset.meshes[0].vertices {
            let t = Vec3::from(vertex.position) + Vec3::splat(0.5);
            vertex.position = (min + (max - min) * t).to_array();
        }
        asset
    };
    let mut scene = Scene::new(&device, &queue);
    // Inward-facing single-sided room [-3..3, 0..2.25, -3..3] with authored
    // world-space vertices under Mat4::IDENTITY so y = 0 and y = 2.25 are
    // exact t == 0 model-space planes, matching compiled level geometry.
    let mut room = bake_box(
        inward(test_support::cube()),
        Vec3::new(-3., 0., -3.),
        Vec3::new(3., 2.25, 3.),
    );
    room.materials[0].base = [0.7, 0.7, 0.7, 1.];
    room.materials[0].metallic = 0.;
    room.materials[0].roughness = 1.;
    add_static(&device, &queue, &mut scene, room, Mat4::IDENTITY);
    // 0.24 m dark outer backing shell wrapping the room (roof at y = 2.49,
    // underside at y = -0.24, outer walls at +-3.24) so any probe pushed
    // behind the ceiling or floor is trapped inside the dark backing cavity.
    let mut shell = bake_box(
        test_support::cube(),
        Vec3::new(-3.24, -0.24, -3.24),
        Vec3::new(3.24, 2.49, 3.24),
    );
    shell.materials[0].base = [0., 0., 0., 1.];
    shell.materials[0].metallic = 0.;
    shell.materials[0].roughness = 1.;
    shell.materials[0].double_sided = false;
    add_static(&device, &queue, &mut scene, shell, Mat4::IDENTITY);
    scene
        .add_light(
            &device,
            &queue,
            crate::Light {
                position: Vec3::new(0., 1.125, 0.),
                intensity: 40.,
                range: 20.,
                casts_shadow: false,
                ..Default::default()
            },
        )
        .unwrap();

    let volume = DynamicGiVolume {
        origin: Vec3::new(-1.5, -0.75, -1.5),
        spacing: Vec3::splat(0.75),
        probes: [5, 6, 5],
    };
    scene.set_dynamic_gi_volumes(&device, &[volume]).unwrap();

    let input = input(Vec3::new(0., 1.125, 0.5));
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);

    let view = Vec3::new(0.6, -0.5, 0.6).normalize();
    let view_xz = Vec3::new(view.x, 0., view.z);
    let midpoints = [
        Vec3::new(-0.375, 2.25, -0.375),
        Vec3::new(0.375, 2.25, -0.375),
        Vec3::new(-0.375, 2.25, 0.375),
        Vec3::new(0.375, 2.25, 0.375),
    ];
    let lattice_points = [
        Vec3::new(0., 2.25, 0.),
        Vec3::new(0.75, 2.25, 0.),
        Vec3::new(-0.75, 2.25, 0.),
        Vec3::new(0., 2.25, 0.75),
        Vec3::new(0., 2.25, -0.75),
    ];
    let mut queries = Vec::new();
    for p in midpoints {
        queries.push((p, Vec3::NEG_Y, view));
    }
    for p in lattice_points {
        queries.push((p, Vec3::NEG_Y, view));
        // Bias-centered position whose visibility point lands under the lattice point.
        queries.push((p - 0.135 * view_xz, Vec3::NEG_Y, view));
    }

    let [nx, ny, _] = volume.probes;
    let probe_index = |i: u32, j: u32, k: u32| (k * nx * ny + j * nx + i) as usize;

    for frame in 1..=10 {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        let offsets = renderer.test_dynamic_gi().test_offsets(&device, &queue, 0);
        let state = renderer.test_dynamic_gi().test_state(&device, &queue, 0);
        let probe_states = state
            .iter()
            .find(|(name, _)| *name == "probe states")
            .expect("probe states")
            .1
            .as_slice();
        for k in 1..=3 {
            for i in 1..=3 {
                for (label, j, expected_sign) in [("floor", 1u32, 1f32), ("ceiling", 4u32, -1f32)] {
                    let idx = probe_index(i, j, k);
                    let words = &probe_states[idx * 4..(idx + 1) * 4];
                    let blended = (words[1] >> 16) & 15 != 0;
                    let backfaces = (words[1] >> 20) as f32 / 1024.;
                    let surfaced = (words[3] >> 24) & 1 != 0;
                    let lights = if blended && backfaces <= 0.25 {
                        if surfaced { 1.0 } else { 0.5 }
                    } else {
                        0.0
                    };
                    let offset_y = offsets[idx][1];
                    assert_eq!(
                        lights, 1.0,
                        "frame {frame} {label} probe ({i},{j},{k}): lights={lights}, backfaces={backfaces}, surfaced={surfaced}, blended={blended}"
                    );
                    assert_eq!(
                        backfaces, 0.0,
                        "frame {frame} {label} probe ({i},{j},{k}): expected 0 backfaces, got {backfaces}"
                    );
                    if expected_sign < 0. {
                        assert!(
                            offset_y < -0.08,
                            "frame {frame} ceiling probe ({i},{j},{k}): expected offset.y < -0.08, got {offset_y}"
                        );
                    } else {
                        assert!(
                            offset_y > 0.08,
                            "frame {frame} floor probe ({i},{j},{k}): expected offset.y > 0.08, got {offset_y}"
                        );
                    }
                }
            }
        }

        let answers = irradiance_seen(&device, &queue, &renderer, &queries, Receiver::Static);
        let midpoint_min = answers[..midpoints.len()]
            .iter()
            .map(|a| {
                assert!(
                    (a[3] - 1.).abs() <= 1e-4,
                    "frame {frame} midpoint share {}",
                    a[3]
                );
                a[0].min(a[1]).min(a[2])
            })
            .fold(f32::INFINITY, f32::min);
        assert!(
            midpoint_min > 0.1,
            "frame {frame}: ceiling midpoint irradiance too dark ({midpoint_min})"
        );
        for (idx, answer) in answers[midpoints.len()..].iter().enumerate() {
            let pos = queries[midpoints.len() + idx].0;
            let light = answer[0].min(answer[1]).min(answer[2]);
            assert!(
                (answer[3] - 1.).abs() <= 1e-4 && light >= 0.70 * midpoint_min,
                "frame {frame} ceiling sample at {pos}: light={light}, share={}, midpoint_min={midpoint_min} (ratio {:.3})",
                answer[3],
                light / midpoint_min
            );
        }
    }

    // Wall-adjacent ceiling-coplanar and unbacked-shell FMA guard: in an unlit
    // sealed single-sided room whose vertical walls sit only 1 mm (`x = +-1.501`)
    // beyond the ceiling-plane probes at `x = +-1.500` under a bright exterior
    // sky, verify zero exterior sky leak both for exact `t == 0` authored
    // vertices (`Mat4::IDENTITY`) and for non-power-of-two `scale.y = 2.25`
    // (`1 / 2.25` FMA rounding +1 ULP behind the unbacked ceiling).
    for identity_vertices in [true, false] {
        let mut dark_scene = Scene::new(&device, &queue);
        let bright_sky = uniform_environment(&device, &queue, &mut dark_scene, [10., 10., 10.]);
        let mut sealed = inward(test_support::cube());
        sealed.materials[0].base = [0., 0., 0., 1.];
        sealed.materials[0].metallic = 0.;
        sealed.materials[0].roughness = 1.;
        if identity_vertices {
            sealed = bake_box(
                sealed,
                Vec3::new(-1.501, 0., -1.501),
                Vec3::new(1.501, 2.25, 1.501),
            );
            add_static(&device, &queue, &mut dark_scene, sealed, Mat4::IDENTITY);
        } else {
            add_static(
                &device,
                &queue,
                &mut dark_scene,
                sealed,
                Mat4::from_translation(Vec3::new(0., 1.125, 0.))
                    * Mat4::from_scale(Vec3::new(3.002, 2.25, 3.002)),
            );
        }
        dark_scene
            .set_dynamic_gi_volumes(
                &device,
                &[DynamicGiVolume {
                    // Keep y = 2.25 bit-exact on the ceiling and x = +-1.500 only
                    // 1 mm inside the x = +-1.501 walls, while offsetting z off the
                    // cube's x = z triangle-diagonal edge so the oracle measures
                    // coplanar t = 0 handling rather than Möller-Trumbore diagonal
                    // edge tie-breaking on an unbacked zero-thickness quad.
                    origin: Vec3::new(-2.25, 0., -2.10),
                    spacing: Vec3::splat(0.75),
                    probes: [7, 4, 7],
                }],
            )
            .unwrap();
        let eye = Vec3::new(0., 1.125, 0.5);
        let mut dark_input = self::input(eye);
        dark_input.environment = crate::FrameEnvironment::Map(bright_sky);
        let mut dark_renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        render(
            &device,
            &queue,
            &mut dark_renderer,
            &mut dark_scene,
            &dark_input,
            &settings,
            2,
        );
        let corner_points = [
            Vec3::new(0., 2.25, 0.15),
            Vec3::new(1.45, 2.25, 0.15),
            Vec3::new(1.45, 2.25, 0.90),
        ];
        let corner_queries = corner_points.map(|pos| (pos, Vec3::NEG_Y, (eye - pos).normalize()));
        let sealed_light = irradiance_seen(
            &device,
            &queue,
            &dark_renderer,
            &corner_queries,
            Receiver::Static,
        );
        for (idx, sample) in sealed_light.iter().enumerate() {
            let peak = sample[0].max(sample[1]).max(sample[2]);
            assert!(
                peak <= 1e-4 && (sample[3] - 1.).abs() <= 1e-4,
                "identity={identity_vertices} ceiling-wall corner query {idx} leaked exterior sky: {sample:?}"
            );
        }
    }
}

// A sliding slab initially encloses the probes beside a doorway. Once it
// clears them, the floor sees a uniform white sky. Waiting for a staggered
// classification cycle leaves the old shadow for dozens of frames, then
// changes the wall after the door has stopped. G-6 allows six frames.
#[test]
fn opening_a_door_restores_sky_light_before_the_shadow_can_pop() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut input = input(Vec3::new(0., 1., 6.));
    input.environment =
        crate::FrameEnvironment::Map(uniform_environment(&device, &queue, &mut scene, [1.; 3]));
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::new(-0.5, 0.5, -0.5),
                spacing: Vec3::ONE,
                probes: [2; 3],
            }],
        )
        .unwrap();
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(-Vec3::Y * 0.5) * Mat4::from_scale(Vec3::new(16., 1., 16.)),
        Mobility::Static,
        |material| material.base = [0., 0., 0., 1.],
    );
    let mut slab = test_support::cube();
    slab.materials[0].double_sided = false;
    let model = scene.add_asset(&device, &queue, slab).unwrap().model;
    let mut state = InstanceState::new(model);
    state.pose = Mat4::from_translation(Vec3::Y) * Mat4::from_scale(Vec3::splat(2.));
    let door = scene
        .add_instance(&device, &queue, state, Mobility::MovingStructure)
        .unwrap();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut light = |scene: &mut Scene, frames| {
        render(
            &device,
            &queue,
            &mut renderer,
            scene,
            &input,
            &settings,
            frames,
        );
        let sample = irradiance_seen(
            &device,
            &queue,
            &renderer,
            &[(Vec3::new(0., 0.5, 0.), Vec3::Y, Vec3::Y)],
            Receiver::Static,
        )[0];
        sample[0] * sample[3]
    };
    let closed = light(&mut scene, 48);
    state.pose = Mat4::from_translation(Vec3::X * 8.) * state.pose;
    scene.set_instance(&queue, door, state).unwrap();
    let open = light(&mut scene, 6);
    let settled = light(&mut scene, 48);
    assert!(
        closed < 0.01 && settled > 0.8 && (open - settled).abs() < 0.1,
        "door closed {closed}, after six frames {open}, settled {settled}"
    );
}

// A moving shadow caster behind the room and a changing light whose
// range never reaches it must not change either the wall's irradiance or
// the cost of maintaining probes buried in its divider. A global edit
// window forces those probes to trace 32 fixed rays instead of four and
// makes unchanged depth estimates chase individual samples. Compare with
// the same submitted frames in a second run with the prop and lamp held.
#[test]
fn distant_motion_and_light_edits_leave_a_sealed_rooms_history_alone() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let run = |moving: bool| {
        let mut scene = Scene::new(&device, &queue);
        add_cube(
            &device,
            &queue,
            &mut scene,
            Mat4::from_scale(Vec3::splat(4.)),
            Mobility::Static,
            |m| {
                m.base = [0.15, 0.15, 0.15, 1.];
                m.metallic = 0.;
                m.double_sided = true;
            },
        );
        add_cube(
            &device,
            &queue,
            &mut scene,
            Mat4::from_translation(Vec3::X * -1.5) * Mat4::from_scale(Vec3::new(0.8, 3.5, 3.5)),
            Mobility::Static,
            |m| m.double_sided = false,
        );
        add_cube(
            &device,
            &queue,
            &mut scene,
            Mat4::from_translation(Vec3::X * 1.85) * Mat4::from_scale(Vec3::new(0.1, 3., 0.5)),
            Mobility::Static,
            |m| m.emissive = [8., 5., 2.],
        );
        let mut lamp = crate::Light {
            position: Vec3::X * 30.,
            intensity: 500.,
            range: 3.,
            ..Default::default()
        };
        let light = scene.add_light(&device, &queue, lamp).unwrap();
        let ids = scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap();
        let model = ids.model;
        let (emission, texture) = test_support::emission_field(&device, [17, 9], &mut scene);
        scene
            .set_ray_emission(&queue, ids.materials[0], Some(emission))
            .unwrap();
        let mut state = InstanceState {
            pose: Mat4::from_translation(lamp.position),
            visible: false,
            ..InstanceState::new(model)
        };
        let prop = scene
            .add_instance(&device, &queue, state, Mobility::MovingStructure)
            .unwrap();
        scene
            .set_dynamic_gi_volumes(
                &device,
                &[DynamicGiVolume {
                    origin: Vec3::new(-1.5, -1., -1.),
                    spacing: Vec3::ONE,
                    probes: [4, 3, 3],
                }],
            )
            .unwrap();
        // The grid covers the room. Only distant edge cells enter or
        // leave, so an edit across the whole grid would disturb the control.
        let mut grid = crate::LightGrid {
            origin: Vec3::new(-32., -4., -4.),
            cells: [64, 8, 8],
            cell_size: Vec3::ONE,
            step: 0.,
        };
        scene.set_light_grid(&device, &queue, Some(grid)).unwrap();
        // At this distance the control stays on ordinary turns throughout
        // both runs, so a pause cannot account for any difference.
        let input = input(Vec3::Z * 56.);
        let settings = settings(DynamicGiQuality::High);
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            80,
        );
        let mut wall = Vec::new();
        let mut fixed = 0;
        let mut turns = 0;
        for frame in 0..120 {
            if moving {
                grid.origin.x = if frame % 2 == 0 { -31. } else { -32. };
                scene.set_light_grid(&device, &queue, Some(grid)).unwrap();
                let t = frame as f32 * 0.1;
                state.pose = Mat4::from_translation(lamp.position + Vec3::Y * t.sin())
                    * Mat4::from_rotation_y(t);
                scene.set_instance(&queue, prop, state).unwrap();
                // This luminous prop is outside the sealed room. Vary its
                // actual half-float radiance between zero and eight.
                let texel = if frame % 2 == 0 { 0x4800u16 } else { 0 };
                queue.write_texture(
                    texture.as_image_copy(),
                    bytemuck::cast_slice(&[texel; 17 * 9 * 4]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(17 * 8),
                        rows_per_image: None,
                    },
                    texture.size(),
                );
                scene.shader_resource_written(emission).unwrap();
                lamp.intensity += 1.;
                scene.set_light(&queue, light, lamp).unwrap();
            }
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            if frame % 12 == 11 {
                let sample = irradiance(&device, &queue, &renderer, &[(Vec3::X * 0.5, Vec3::X)])[0];
                wall.push(sample[0] * sample[3]);
            }
            if frame >= 108 {
                let stage = renderer.test_dynamic_gi();
                let rays = stage.test_probe_rays(&device, &queue, 0);
                turns += rays.iter().filter(|&&r| r > 0).count();
                fixed += stage.test_traced_rays(&device, &queue, 0) - rays.iter().sum::<u32>();
            }
        }
        let stage = renderer.test_dynamic_gi();
        let shares = stage.test_backface_shares(&device, &queue, 0);
        assert!(
            shares.iter().any(|&s| s > 0.95),
            "no probe in divider: {shares:?}"
        );
        assert!(
            turns > 0 && wall.iter().all(|&v| v > 0.01),
            "no lit wall: {wall:?}"
        );
        let depth = test_support::read_words(
            &device,
            &queue,
            &stage.test_volume(0).unwrap().buffers.depth_history,
        );
        (wall, depth, turns, fixed, shares)
    };
    let (reference, depth, reference_turns, _, reference_shares) = run(false);
    let (wall, observed, turns, fixed, shares) = run(true);
    assert_eq!(
        turns, reference_turns,
        "a distant edit changed scheduled turns"
    );
    assert_eq!(
        shares, reference_shares,
        "a distant edit changed probe classification"
    );
    assert_eq!(
        fixed as usize,
        4 * turns,
        "{fixed} fixed rays over {turns} turns"
    );
    // Even two stationary control runs can differ in unused depth
    // moments inside the solid divider. These fully back-facing probes
    // never contribute light (G-9). Compare all other histories exactly.
    let texels = crate::shading::dynamic_gi::DEPTH_RESOLUTION.pow(2) as usize;
    for (i, &backfaces) in shares.iter().enumerate() {
        if backfaces < 1. {
            let range = i * texels..(i + 1) * texels;
            assert!(
                observed[range.clone()] == depth[range],
                "a distant edit changed probe {i}'s depth history"
            );
        }
    }
    for (&actual, expected) in wall.iter().zip(reference) {
        assert!(
            (actual - expected).abs() < 0.005 * expected,
            "wall {actual}, still {expected}"
        );
    }
}

// A door opens between submissions, before a rebase and the addition of
// another cascade. The retained probes are inside a solid before and in
// empty space after. Missing the cursor or failing to translate the swept
// bounds lets old back faces survive the first complete rescan.
#[test]
fn a_retained_cascade_rechecks_a_door_that_moved_before_a_rebase() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut slab = test_support::cube();
    slab.materials[0].double_sided = false;
    let model = scene.add_asset(&device, &queue, slab).unwrap().model;
    let mut door = InstanceState {
        visible: false,
        pose: Mat4::from_scale(Vec3::splat(3.)),
        ..InstanceState::new(model)
    };
    let id = scene
        .add_instance(&device, &queue, door, Mobility::MovingStructure)
        .unwrap();
    let mut coarse = DynamicGiVolume {
        origin: Vec3::splat(-0.5),
        spacing: Vec3::ONE,
        probes: [2; 3],
    };
    scene.set_dynamic_gi_volumes(&device, &[coarse]).unwrap();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input(Vec3::ZERO),
        &settings,
        48,
    );
    let closed = renderer
        .test_dynamic_gi()
        .test_backface_shares(&device, &queue, 0);
    assert!(
        closed.iter().all(|&s| s > 0.95),
        "expected probes inside the blocker: {closed:?}"
    );
    door.pose = Mat4::from_translation(Vec3::X * 8.) * door.pose;
    scene.set_instance(&queue, id, door).unwrap();
    let to = Vec3::new(512., -64., 16.);
    scene.move_origin(&device, &queue, to).unwrap();
    coarse.origin -= to;
    let fine = DynamicGiVolume {
        origin: -to - Vec3::splat(0.5),
        spacing: Vec3::splat(0.25),
        probes: [5; 3],
    };
    scene
        .set_dynamic_gi_volumes(&device, &[fine, coarse])
        .unwrap();
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input(-to),
        &settings,
        1,
    );
    let stage = renderer.test_dynamic_gi();
    let opened = stage.test_backface_shares(&device, &queue, 1);
    assert!(
        opened.iter().all(|&s| s == 0.),
        "stale closed-door occupancy after rebase: {opened:?}"
    );
    let rotated = stage
        .test_probe_rays(&device, &queue, 1)
        .iter()
        .sum::<u32>();
    let fixed = stage.test_traced_rays(&device, &queue, 1) - rotated;
    assert_eq!(
        fixed,
        8 * 32,
        "all eight retained probes must recheck the open path, not restart"
    );
}

// A shutter well beyond the stored depth exposes half the sky. An
// all-or-nothing threshold on the change of the open fraction stalls
// part way to the new value, even with ample samples. Compare the light
// a receiver gets after each change with the half-open geometric limit.
#[test]
fn a_distant_shutter_exposes_half_the_sky_without_a_long_tail() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let roof = Mat4::from_translation(Vec3::Y * 6.) * Mat4::from_scale(Vec3::new(200., 0.2, 200.));
    let model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let mut shutter = InstanceState {
        pose: roof,
        ..InstanceState::new(model)
    };
    let id = scene
        .add_instance(&device, &queue, shutter, Mobility::MovingStructure)
        .unwrap();
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_translation(Vec3::Y * -0.1) * Mat4::from_scale(Vec3::new(200., 0.2, 200.)),
        Mobility::Static,
        |_| {},
    );
    scene
        .set_dynamic_gi_volumes(
            &device,
            &[DynamicGiVolume {
                origin: Vec3::new(-0.5, 0.5, -0.5),
                spacing: Vec3::ONE,
                probes: [2; 3],
            }],
        )
        .unwrap();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let input = input(Vec3::Y);
    let mut observe = |scene: &mut Scene, frames| {
        render(
            &device,
            &queue,
            &mut renderer,
            scene,
            &input,
            &settings,
            frames,
        );
        let [sky, share] =
            sky_visibility(&device, &queue, &renderer, &[(Vec3::Y * 0.5, Vec3::Y)])[0];
        assert!(share > 0.99, "the receiver lost probe coverage: {share}");
        sky
    };
    let before = observe(&mut scene, 48);
    shutter.pose = Mat4::from_translation(Vec3::X * 100.) * roof;
    scene.set_instance(&queue, id, shutter).unwrap();
    let half = observe(&mut scene, 6);
    shutter.pose = roof;
    scene.set_instance(&queue, id, shutter).unwrap();
    let after = observe(&mut scene, 6);
    assert!(
        before < 0.04 && (half - 0.5).abs() < 0.15 && after < 0.14,
        "closed {before}, half open {half}, closed {after}"
    );
}

// No surfaces, lights or emissive sampling. Every probe direction
// escapes. Classification rays carry no light. A misplaced fixed ray
// can leave a plausible mean while losing an individual sky sample.
#[test]
fn each_probe_ray_returns_sky_or_classification_only() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let sky = [0.5, 0.25, 0.125];
    let environment = uniform_environment(&device, &queue, &mut scene, sky);
    scene
        .set_dynamic_gi_volumes(&device, &[PLATE_VOLUME])
        .unwrap();
    let mut input = input(Vec3::new(0., 0., 1.));
    input.environment = crate::FrameEnvironment::Map(environment);
    let settings = settings(DynamicGiQuality::Low);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut turns = Vec::new();
    for tick in 0..4 {
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        let gi = renderer.test_dynamic_gi();
        let count = gi.test_traced_rays(&device, &queue, 0) as usize;
        let rays = &gi.test_volume(0).unwrap().rays;
        let list = test_support::read(&device, &queue, rays.list.texture(), 8);
        let bytes = test_support::read(&device, &queue, rays.results.texture(), 16);
        let budget = gi.test_probe_rays(&device, &queue, 0);
        turns.resize(budget.len(), 0);
        for (turn, &samples) in turns.iter_mut().zip(&budget) {
            *turn += u32::from(samples > 0);
        }
        let mut assigned = std::collections::BTreeSet::new();
        let mut seen = [0; 2];
        for i in 0..count {
            let words = bytemuck::cast_slice::<u8, u32>(&list[8 * i..8 * i + 8]);
            let index = words[1] & 1023;
            let probe = (words[0] & 0xffffff) as usize;
            assert!(
                assigned.insert((probe, index)),
                "tick {tick}: duplicate probe {probe} ray {index}"
            );
            let fixed = index >= budget[probe];
            let half = |off: usize| test_support::half(&bytes[i * 16 + off..]);
            let dir = Vec3::from_array([0, 2, 4].map(half));
            let label = format!(
                "tick {tick}, probe {}, ray {index} at {i}: {dir}",
                words[0] & 0xffffff
            );
            // A binary16 component is within 2^-10 relative error.
            assert!((dir.length() - 1.).abs() <= 1. / 1024., "{label}");
            assert_eq!(half(6), -1., "{label}");
            if fixed {
                // The second turn classifies from all 32 equal-area
                // latitude bands. Their midpoints are exact binary16.
                // Rotate clockwise by the golden angle per band.
                let band = index - budget[probe];
                assert!(
                    band < 32 && turns[probe] == 2 && budget[probe] > 0,
                    "{label}"
                );
                let z = (31. - 2. * band as f32) / 32.;
                assert_eq!(dir.z, z, "{label}");
                let angle = f64::from(band) * std::f64::consts::PI * (5f64.sqrt() - 3.);
                let (sin, cos) = angle.sin_cos();
                let tangent = Vec3::new(-sin as f32, cos as f32, 0.);
                // Tangential projection rejects reversed handedness
                // or a band swap. Allow a half step plus f32 reduction
                // of the angle (under 32 turns).
                let error = 1. / 1024. + 32. * std::f32::consts::TAU * f32::EPSILON;
                assert!(
                    dir.dot(tangent).abs() <= error && dir.x * cos as f32 + dir.y * sin as f32 > 0.,
                    "{label}"
                );
            }
            assert_eq!(
                [10, 8, 12].map(half),
                if fixed { [0.; 3] } else { sky },
                "{label}"
            );
            seen[usize::from(fixed)] += 1;
        }
        assert_eq!(seen[0], budget.iter().sum::<u32>(), "tick {tick}");
        assert!(seen[0] > 0, "tick {tick}: {seen:?}");
        let second = budget
            .iter()
            .zip(&turns)
            .filter(|&(&n, &t)| n > 0 && t == 2)
            .count();
        assert_eq!(seen[1] as usize, second * 32, "tick {tick}: {seen:?}");
    }
}

// A panel raised to (0,10,0) casts through (5,5,0) onto (10,0,0).
// The same blocker seen from its rest plane casts upward instead.
#[test]
fn displaced_emitter_shadow_and_moving_receiver_follow_the_raised_panel() {
    use super::{buffers::VolumeUniform, emitters, frame};
    use bytemuck::Zeroable;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let material = scene
        .add_materials(
            &device,
            &queue,
            &[crate::asset::Material {
                emissive: [2.; 3],
                ..Default::default()
            }],
            &[],
        )
        .unwrap()[0];
    let points = [[-0.2, 0., -0.2], [0., 0., 0.2], [0.2, 0., -0.2]];
    let mesh = crate::ModelMesh {
        material,
        vertices: points
            .map(|position| crate::asset::Vertex {
                position,
                normal: [0., -1., 0.],
                tangent: [1., 0., 0., 1.],
                color: [1.; 4],
                uv: [0.; 2],
                uv1: [0.; 2],
            })
            .to_vec(),
        indices: vec![0, 2, 1],
        deformation: Default::default(),
    };
    let model = scene
        .add_model(
            &device,
            &queue,
            crate::PreparedModel::new(vec![mesh])
                .unwrap()
                .with_ray_displacement()
                .unwrap(),
        )
        .unwrap();
    let id = scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(model),
            Mobility::MovingStructure,
        )
        .unwrap();
    let sources = emitters::Cache::default().sources(&scene, !0);
    scene
        .set_instance_ray_positions(id, Some(points.map(|[x, _, z]| [x, 10., z]).into()))
        .unwrap();
    scene.prepare_displacements(&device, &queue, !0, 0., true, |_, _, _| true);
    scene.finish_displacements(&device, &queue, false);
    let mut moving = frame::MovingBounds::default();
    let placement = DynamicGiVolume {
        origin: Vec3::new(0., 10., 0.),
        spacing: Vec3::ONE,
        probes: [2; 3],
    };
    frame::moving_bounds(&scene, &placement, Vec3::ZERO, &mut moving);
    let [panel] = moving.bounds.as_slice() else {
        panic!("raised panel absent from probe allocation")
    };
    assert!(panel.min[1] <= 0. && panel.max[1] >= 10.);
    let revision = scene.gi_edits.revision();
    let blocker = Vec3::new(5., 5., 0.);
    scene.gi_edits.record([blocker - 0.1, blocker + 0.1], true);
    let mut volume = VolumeUniform {
        origin: [10., 0., 0.],
        spacing: [0.25; 3],
        probes: [2; 3],
        max_distance: 0.375,
        ..VolumeUniform::zeroed()
    };
    let mut bounds = Vec::new();
    frame::local_edits(&scene, &sources, &[], revision, &mut volume, &mut bounds);
    let probe = Vec3::from_array(volume.origin);
    assert!(
        bounds.iter().any(|b| b.kind == 1
            && probe.cmpge(Vec3::from_array(b.min)).all()
            && probe.cmple(Vec3::from_array(b.max)).all()),
        "shadow does not reach the probe"
    );
}

// No material, pose, light or view changes after convergence. Only the
// portable binding regains enough capacity for the requested geometry.
#[test]
fn displaced_recovery_wakes_settled_probes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut scene, input, (id, _)) = floor_scene(&device, &queue);
    let [positions, _] = test_support::ray_cube(&device, &queue, &mut scene, id);
    scene
        .set_instance_ray_positions(id, Some(positions))
        .unwrap();
    scene.rays.limit_bvh_to_current_use(true);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let paused = render_until_paused(
        (&device, &queue),
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        400,
    );
    assert!(paused.is_some());
    assert_eq!(
        scene.ray_displacement(id).unwrap(),
        crate::RayDisplacement::DeviceLimit
    );
    scene.rays.limit_bvh_to_current_use(false);
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert_eq!(
        scene.ray_displacement(id).unwrap(),
        crate::RayDisplacement::Active
    );
    assert!(!renderer.test_dynamic_gi().test_paused(&device, &queue, 0));
    assert!(
        renderer
            .test_dynamic_gi()
            .test_traced_rays(&device, &queue, 0)
            > 0
    );
}

#[test]
fn ddgi_ordinary_motion_preserves_a_settled_volume() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut scene, input, (_, mut state)) = floor_scene(&device, &queue);
    let other = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    assert!(
        render_until_paused(
            (&device, &queue),
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            400
        )
        .is_some()
    );
    let atlas = |renderer: &TestRenderer| {
        test_support::read(
            &device,
            &queue,
            renderer.test_dynamic_gi().probes().texture(),
            8,
        )
    };
    let before = atlas(&renderer);
    let mut check = |scene: &mut Scene, edit: &str| {
        render(&device, &queue, &mut renderer, scene, &input, &settings, 1);
        let gi = renderer.test_dynamic_gi();
        assert!(gi.test_paused(&device, &queue, 0), "{edit}");
        assert_eq!(gi.test_traced_rays(&device, &queue, 0), 0, "{edit}");
        assert!(
            atlas(&renderer) == before,
            "probe texture changed on {edit}"
        );
    };
    state.pose = Mat4::IDENTITY;
    let id = scene
        .add_instance(&device, &queue, state, Mobility::Moving)
        .unwrap();
    check(&mut scene, "add");
    state.pose = Mat4::from_translation(Vec3::X);
    scene.set_instance(&queue, id, state).unwrap();
    check(&mut scene, "move");
    scene
        .set_instance_material_override(
            &queue,
            id,
            Some(crate::MaterialOverride {
                emissive: [2.; 3],
                ..Default::default()
            }),
        )
        .unwrap();
    check(&mut scene, "override");
    for visible in [false, true] {
        state.capture_visible = visible;
        scene.set_instance(&queue, id, state).unwrap();
        check(&mut scene, "capture visibility");
    }
    state.model = other;
    scene.set_instance(&queue, id, state).unwrap();
    check(&mut scene, "swap");
    scene.remove_instance(id).unwrap();
    check(&mut scene, "remove");
}

#[test]
fn ddgi_shared_edits_follow_capture_visible_contributors() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let input = input(8. * Vec3::Z);
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let ids = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap();
    let material = ids.materials[0];
    let state = InstanceState::new(ids.model);
    scene
        .add_instance(&device, &queue, state, Mobility::Moving)
        .unwrap();
    let structure = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                capture_visible: false,
                ..state
            },
            Mobility::MovingStructure,
        )
        .unwrap();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    for contributes in [false, true] {
        if contributes {
            scene.set_instance(&queue, structure, state).unwrap();
        }
        for edit_model in [false, true] {
            assert!(
                render_until_paused(gpu, &mut renderer, &mut scene, &input, &settings, 400)
                    .is_some()
            );
            if edit_model {
                let mut mesh = test_support::cube().meshes.remove(0);
                for vertex in &mut mesh.vertices {
                    vertex.position[0] *= if contributes { 2. } else { 0.5 };
                }
                let replacement = crate::PreparedModel::new(vec![crate::ModelMesh {
                    vertices: mesh.vertices,
                    indices: mesh.indices,
                    material,
                    deformation: mesh.deformation,
                }])
                .unwrap();
                scene
                    .set_model(&device, &queue, ids.model, replacement)
                    .unwrap();
            } else {
                let mut values = scene.material(material).unwrap();
                values.emission = if contributes { [0.; 3] } else { [1.; 3] };
                scene.set_material(&queue, material, values).unwrap();
            }
            render(
                &device,
                &queue,
                &mut renderer,
                &mut scene,
                &input,
                &settings,
                1,
            );
            let gi = renderer.test_dynamic_gi();
            let rays = gi.test_traced_rays(&device, &queue, 0);
            assert_eq!(
                rays > 0,
                contributes,
                "edit_model={edit_model}, rays={rays}"
            );
            assert_eq!(
                gi.test_paused(&device, &queue, 0),
                !contributes,
                "edit_model={edit_model}"
            );
        }
    }
}

#[test]
fn ddgi_moving_receiver_samples_a_paused_volume() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let input = input(8. * Vec3::Z);
    // A distant luminous enclosure leaves the probe cells empty. Without
    // DDGI the receiver has no lighting at all, including environment fill.
    add_cube(
        &device,
        &queue,
        &mut scene,
        Mat4::from_scale(Vec3::splat(20.)),
        Mobility::Static,
        |m| {
            m.unlit = true;
            m.base = [0.5, 0.5, 0.5, 1.];
        },
    );
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let mut cube = test_support::cube();
    cube.materials[0].base = [0., 1., 0., 1.];
    cube.materials[0].metallic = 0.;
    cube.materials[0].roughness = 1.;
    let model = scene.add_asset(&device, &queue, cube).unwrap().model;
    let output = crate::view::targets::target(&device, "moving receiver", SIZE, gbuffer::COLOR);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    assert!(
        render_until_paused(
            (&device, &queue),
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            400
        )
        .is_some()
    );
    let id = scene
        .add_instance(&device, &queue, InstanceState::new(model), Mobility::Moving)
        .unwrap();
    for x in [-1., 0., 1.] {
        let pose = Mat4::from_translation(Vec3::X * x);
        scene
            .set_instance(
                &queue,
                id,
                InstanceState {
                    pose,
                    ..InstanceState::new(model)
                },
            )
            .unwrap();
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

        let front = Vec3::new(x, 0., 0.5);
        let ndc = (input.camera.projection * input.camera.view).project_point3(front);
        let column = ((ndc.x + 1.) * 0.5 * SIZE[0] as f32) as u32;
        let at = ((SIZE[1] / 2) * SIZE[0] + column) as usize * 8;
        let bytes = test_support::read(&device, &queue, output.texture(), 8);
        let red = test_support::half(&bytes[at..]);
        let green = test_support::half(&bytes[at + 2..]);
        assert!(green > 0.2 && green > 2. * red, "x={x}: {red}, {green}");
        let fixed = irradiance_seen(
            &device,
            &queue,
            &renderer,
            &along(&[(front, Vec3::Z)]),
            Receiver::Static,
        );
        assert_eq!(fixed[0][3], 0., "expected dormant probes: {fixed:?}");
        assert!(renderer.test_dynamic_gi().test_paused(&device, &queue, 0));
        let sample = irradiance(
            &device,
            &queue,
            &renderer,
            &[(Vec3::new(x, 0.501, 0.), Vec3::Y)],
        )[0];
        assert!(
            close(sample[0], 0.5, 0.005) && sample[3] == 1.,
            "{sample:?}"
        );
        assert_eq!(
            renderer
                .test_dynamic_gi()
                .test_traced_rays(&device, &queue, 0),
            0
        );
    }
}

#[test]
fn ddgi_ordinary_deformation_does_not_wake_probes() {
    use crate::content::identity::Identity;
    let Some((device, queue)) = test_support::ray_tracing_device(|l| l) else {
        return;
    };
    let (mut scene, input, _) = floor_scene(&device, &queue);
    let mut cube = test_support::cube();
    cube.meshes[0].deformation.influences = vec![
        crate::deformation::Influence {
            joints: [0; 4],
            weights: [1., 0., 0., 0.]
        };
        cube.meshes[0].vertices.len()
    ];
    let model = scene.add_asset(&device, &queue, cube).unwrap().model;
    let settings = Settings {
        hardware_ray_tracing: true,
        ..settings(DynamicGiQuality::High)
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    assert!(
        render_until_paused(
            (&device, &queue),
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            400
        )
        .is_some()
    );
    let id = scene
        .add_instance(&device, &queue, InstanceState::new(model), Mobility::Moving)
        .unwrap();
    for y in [0., 0.3, -0.2] {
        scene
            .set_instance_deformation(&queue, id, &[Mat4::from_translation(Vec3::Y * y)], &[])
            .unwrap();
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            1,
        );
        assert!(scene.acceleration_structures().unwrap().holds(id.index()));
        assert_eq!(
            renderer
                .test_dynamic_gi()
                .test_traced_rays(&device, &queue, 0),
            0
        );
    }
}

#[test]
fn ddgi_ordinary_emission_does_not_light_the_room() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    add_room(&device, &queue, &mut scene);
    let mut panel = test_support::cube();
    // Keep only the -Z face, towards the centre of the room.
    panel.meshes[0].indices = panel.meshes[0].indices[24..30].to_vec();
    panel.materials[0].emissive = [8.; 3];
    let model = scene.add_asset(&device, &queue, panel).unwrap().model;
    let state = InstanceState {
        pose: Mat4::from_translation(Vec3::Z * 3.) * Mat4::from_scale(Vec3::new(4., 4., 1.)),
        ..InstanceState::new(model)
    };
    scene.set_dynamic_gi_volumes(&device, &[VOLUME]).unwrap();
    let input = input(4. * Vec3::Z);
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    for mobility in [Mobility::Moving, Mobility::MovingStructure] {
        let id = scene
            .add_instance(&device, &queue, state, mobility)
            .unwrap();
        render(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            16,
        );
        let sample = irradiance(&device, &queue, &renderer, &[(Vec3::ZERO, Vec3::Z)])[0];
        assert!(
            sample[3] > 0.9
                && if mobility == Mobility::Moving {
                    sample[0] == 0.
                } else {
                    sample[0] > 0.1
                },
            "{mobility:?}: {sample:?}"
        );
        scene.remove_instance(id).unwrap();
    }
}

#[test]
fn ddgi_ordinary_animated_records_do_not_advance_lighting() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut scene, mut input, _) = floor_scene(&device, &queue);
    let mut cube = test_support::cube();
    cube.images
        .push(crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
            4,
            4,
            image::Rgba([128, 128, 255, 255]),
        )));
    cube.materials[0].normal_texture = Some(crate::asset::MaterialTexture::new(0));
    cube.materials[0].normal_layers = Some(
        [crate::NormalLayer {
            velocity: [0.05, 0.],
            scale: 1.,
            strength: 1.,
        }; 2],
    );
    let model = scene.add_asset(&device, &queue, cube).unwrap().model;
    scene
        .add_instance(&device, &queue, InstanceState::new(model), Mobility::Moving)
        .unwrap();
    let settings = settings(DynamicGiQuality::High);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    assert!(
        render_until_paused(
            (&device, &queue),
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            400
        )
        .is_some()
    );
    input.elapsed_seconds = 1.;
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert_eq!(
        renderer
            .test_dynamic_gi()
            .test_traced_rays(&device, &queue, 0),
        0
    );
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(model),
            Mobility::MovingStructure,
        )
        .unwrap();
    assert!(
        render_until_paused(
            (&device, &queue),
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            400
        )
        .is_some()
    );
    input.elapsed_seconds = 2.;
    render(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        1,
    );
    assert!(
        renderer
            .test_dynamic_gi()
            .test_traced_rays(&device, &queue, 0)
            > 0
    );
}
