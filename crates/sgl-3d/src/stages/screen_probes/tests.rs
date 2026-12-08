//! The screen probes in real frames: a frame's rays stay within their
//! budget and starve no probe, the probes keep their history across a move
//! of the render origin, two renderers given the same frames hold the same
//! targets byte for byte (D-85), and the shaders' octahedral map is
//! `basis`'s, whose texels' solid angles `basis`'s own test measures.
use super::{COMMON, SCREEN_PROBE_RAY_BUDGET, basis};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, DynamicGiQuality, Settings};
use crate::shading::{self, gbuffer};
use crate::{
    Backdrop, Camera, DynamicGiVolume, FrameInput, HemisphereLight, InstanceState, Mobility, Scene,
    test_support,
};
use glam::{Mat4, Vec3};

/// A render size whose probes, 34 a side, want more rays than a frame's
/// budget: 64 each would be 73,984.
pub(super) const SIZE: [u32; 2] = [512, 512];

pub(super) fn settings(hardware_ray_tracing: bool) -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        dynamic_gi: DynamicGiQuality::Ultra,
        hardware_ray_tracing,
        ..Settings::default()
    }
}

/// The fixture's camera, `along` metres aside.
fn camera(along: f32) -> Camera {
    let eye = Vec3::new(along, 0.5, 3.5);
    Camera {
        view: Mat4::from_translation(-eye),
        projection: crate::perspective(1., 1., 0.1),
        eye,
    }
}

/// A floor, a wall behind it and a cube on it, which fill the view, under a
/// uniform sky, a shadowed sun and a shadowed point light, so a ray's hit
/// draws which of the two lights it takes, within a dynamic GI volume.
pub(super) fn fixture(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, FrameInput) {
    let mut scene = Scene::new(device, queue);
    let texel: Vec<u8> = [0.5, 0.5, 0.5, 1.]
        .iter()
        .flat_map(|&value| test_support::to_half(value).to_le_bytes())
        .collect();
    let environment = scene
        .add_environment(device, queue, &test_support::environment([255; 4], &texel))
        .unwrap();
    for (centre, size, base) in [
        (Vec3::new(0., -2., 0.), Vec3::new(30., 1., 30.), [0.5; 3]),
        (Vec3::new(0., 0., -6.), Vec3::new(30., 30., 1.), [0.5; 3]),
        (Vec3::new(1., -1., -2.), Vec3::ONE, [0.6, 0.2, 0.2]),
    ] {
        let mut cube = test_support::cube();
        cube.materials[0].base = [base[0], base[1], base[2], 1.];
        cube.materials[0].metallic = 0.;
        let model = scene.add_asset(device, queue, cube).unwrap().model;
        scene
            .add_instance(
                device,
                queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(centre) * Mat4::from_scale(size),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
    }
    scene
        .set_dynamic_gi_volumes(
            device,
            &[DynamicGiVolume {
                origin: Vec3::new(-4., -1., -5.),
                spacing: Vec3::splat(2.),
                probes: [5, 4, 5],
            }],
        )
        .unwrap();
    scene
        .add_light(
            device,
            queue,
            crate::Light {
                position: Vec3::new(-0.75, 1., -1.),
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
    let mut input = FrameInput::new(camera(0.));
    input.backdrop = Backdrop::Color([0.; 3]);
    input.hemisphere_light = HemisphereLight {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
    };
    input.environment = crate::FrameEnvironment::Map(environment);
    input.directional_lights[0] = Some(crate::DirectionalLight {
        direction: Vec3::new(0.3, -1., 0.2),
        illuminance: 3.,
        shadow: Some(crate::DirectionalShadow::default()),
        ..Default::default()
    });
    (scene, input)
}

/// One frame of `scene` seen as `input`, submitted and finished.
pub(super) fn render(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
) {
    let output = crate::view::targets::target(device, "screen probe frames", SIZE, gbuffer::COLOR);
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

/// The rays each probe traced in the last frame, tile by tile: its texels
/// of the rays target that hold the frame's serial.
fn traced((device, queue): (&wgpu::Device, &wgpu::Queue), renderer: &mut TestRenderer) -> Vec<u32> {
    let probes = renderer.test_screen_probes();
    let tiles = probes.test_tiles();
    let serial = probes.test_serial();
    let bytes = probes.test_bytes(device, queue);
    let (_, rays) = bytes.iter().find(|(name, _)| *name == "rays").unwrap();
    let words: &[u32] = bytemuck::cast_slice(rays);
    let width = tiles[0] as usize * basis::SIDE;
    let mut traced = vec![0; (tiles[0] * tiles[1]) as usize];
    for (texel, ray) in words.chunks_exact(4).enumerate() {
        if ray[2] == serial {
            let tile = [texel % width / basis::SIDE, texel / width / basis::SIDE];
            traced[tile[1] * tiles[0] as usize + tile[0]] += 1;
        }
    }
    traced
}

// Plausible defects: the probes' shares of the budget sum past it (a fresh
// probe's whole 64 rays counted beside the kept probes' shares, the
// placement's counts a frame late), a probe is left without a ray while
// others take several, or probes that outnumber the budget all trace
// anyway. The oracle is the count of the rays target's texels the frame
// stamped: 1,156 probes that each want 64 rays trace at most the budget
// together, more than half of it, and at least one each, in the frames
// that start them, those that continue them and after a camera cut; under
// a budget of 3,000, which holds two rays a probe and no fresh probe's
// whole 64, a cut's frame still traces more than half of it and every
// probe; under a budget of 100 a frame traces at most 100, and every probe
// exactly once in the twelve frames that take the turns round.
#[test]
fn the_frames_probe_rays_never_pass_their_budget() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let settings = settings(false);
    let (mut scene, mut input) = fixture(&device, &queue);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    for frame in 0..6 {
        input.camera_cut = frame == 4;
        render(gpu, &mut renderer, &mut scene, &input, &settings);
        let traced = traced(gpu, &mut renderer);
        assert_eq!(traced.len(), 34 * 34);
        let all: u32 = traced.iter().sum();
        assert!(
            all <= SCREEN_PROBE_RAY_BUDGET && all > SCREEN_PROBE_RAY_BUDGET / 2,
            "frame {frame}: {all} rays of {SCREEN_PROBE_RAY_BUDGET}"
        );
        let least = traced.iter().min().unwrap();
        assert!(*least > 0, "frame {frame}: a probe traced nothing");
    }
    const TIGHT: u32 = 3_000;
    renderer.test_screen_probes().test_set_budget(TIGHT);
    input.camera_cut = true;
    render(gpu, &mut renderer, &mut scene, &input, &settings);
    let traced_tight = traced(gpu, &mut renderer);
    let all: u32 = traced_tight.iter().sum();
    assert!(
        all <= TIGHT && all > TIGHT / 2,
        "a cut under {TIGHT} rays: {all}"
    );
    assert!(traced_tight.iter().all(|&rays| rays > 0));
    input.camera_cut = false;
    const SCARCE: u32 = 100;
    renderer.test_screen_probes().test_set_budget(SCARCE);
    let mut turns = vec![0; 34 * 34];
    for frame in 0..(34 * 34u32).div_ceil(SCARCE) {
        render(gpu, &mut renderer, &mut scene, &input, &settings);
        let traced = traced(gpu, &mut renderer);
        let all: u32 = traced.iter().sum();
        assert!(
            all <= SCARCE && all > SCARCE / 2,
            "frame {frame}: {all} rays of {SCARCE}"
        );
        for (turns, traced) in turns.iter_mut().zip(traced) {
            *turns += traced;
        }
    }
    assert!(
        turns.iter().all(|&turns| turns == 1),
        "{} probes took no turn, {} more than one",
        turns.iter().filter(|&&turns| turns == 0).count(),
        turns.iter().filter(|&&turns| turns > 1).count()
    );
}

/// The probes the last frame placed, and those of them that found no
/// history: the valid and the fresh flags of their headers' normals.
fn placed_and_fresh(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
) -> [usize; 2] {
    let bytes = renderer.test_screen_probes().test_bytes(device, queue);
    let (_, normals) = bytes.iter().find(|(name, _)| *name == "normals").unwrap();
    let flags = |at: usize| {
        normals
            .chunks_exact(8)
            .filter(|texel| test_support::half(&texel[at..]) > 0.)
            .count()
    };
    [
        flags(6),
        normals
            .chunks_exact(8)
            .filter(|texel| {
                test_support::half(&texel[6..]) > 0. && test_support::half(&texel[4..]) > 0.
            })
            .count(),
    ]
}

// Plausible defect: the probes' kept positions, which stand in the render
// origin of the frame that stored them, are taken to the next frame's
// backwards or not at all, so after the origin moves no probe finds the
// kept probes that share its surface and every one starts afresh. The
// oracle is the placement's own flag: in a still view all but the few
// probes the lattice's offset sets on a surface none stood on (a cube's
// side, a few pixels wide) find their history, under a fiftieth of them,
// across a move of the render origin too; after a camera cut none does.
#[test]
fn an_origin_move_keeps_the_probes_history() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let settings = settings(false);
    let (mut scene, mut input) = fixture(&device, &queue);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let few = 34 * 34 / 50;
    for _ in 0..3 {
        render(gpu, &mut renderer, &mut scene, &input, &settings);
    }
    let [placed, fresh] = placed_and_fresh(gpu, &mut renderer);
    assert!(
        placed == 34 * 34 && fresh < few,
        "still: {fresh} of {placed}"
    );
    let by = Vec3::new(40., -7., 12.);
    scene.move_origin(&device, &queue, by).unwrap();
    let eye = input.camera.eye - by;
    input.camera = Camera {
        view: Mat4::from_translation(-eye),
        eye,
        ..input.camera
    };
    render(gpu, &mut renderer, &mut scene, &input, &settings);
    let [placed, fresh] = placed_and_fresh(gpu, &mut renderer);
    assert!(
        placed == 34 * 34 && fresh < few,
        "after the origin moved: {fresh} of {placed}"
    );
    input.camera_cut = true;
    render(gpu, &mut renderer, &mut scene, &input, &settings);
    assert_eq!(placed_and_fresh(gpu, &mut renderer), [34 * 34, 34 * 34]);
}

/// Renders six frames of the fixture, the camera moving aside from one to
/// the next, on two renderers of one device, each with a scene of its own,
/// and requires the two stages' targets to hold the same bytes after each
/// frame.
fn two_renderers_hold_the_same(gpu: (&wgpu::Device, &wgpu::Queue), settings: &Settings) {
    let mut renderers = [(); 2].map(|()| {
        let (scene, input) = fixture(gpu.0, gpu.1);
        let renderer = TestRenderer::for_test(gpu.0, gpu.1, SIZE, settings);
        (scene, input, renderer)
    });
    for frame in 0..6 {
        let [first, second] = renderers.each_mut().map(|(scene, input, renderer)| {
            input.camera = camera(frame as f32 * 0.05);
            render(gpu, renderer, scene, input, settings);
            assert_eq!(
                renderer.ray_tracing_in_effect(settings, scene),
                settings.hardware_ray_tracing
            );
            renderer.test_screen_probes().test_bytes(gpu.0, gpu.1)
        });
        for ((name, first), (_, second)) in first.iter().zip(&second) {
            assert_eq!(first.len(), second.len(), "frame {frame}: the {name}");
            let differ = first.iter().zip(second).filter(|(a, b)| a != b).count();
            assert_eq!(
                differ, 0,
                "frame {frame}: {differ} bytes of the {name} differ"
            );
            assert!(
                first.iter().any(|&byte| byte != 0),
                "frame {frame}: the {name} hold nothing"
            );
        }
    }
}

// Plausible defects: a probe's kept radiance is scattered to another
// probe's texels by threads whose order decides which hit point a texel
// keeps, a ray's random numbers are seeded by its place in a list the GPU
// fills in its own order, or the placement's counts are read before they
// are written. The oracle is a second renderer: given the same scene,
// settings and frames, through a moving camera whose probes reproject with
// parallax, both hold the same bytes in every target of the stage (D-85).
#[test]
fn two_renderers_agree() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    two_renderers_hold_the_same((&device, &queue), &settings(false));
}

// As `two_renderers_agree`, with the probes' rays traced in hardware.
#[test]
fn two_renderers_agree_tracing_in_hardware() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    two_renderers_hold_the_same((&device, &queue), &settings(true));
}

/// The square's points the twins are compared at, a side: the centres of a
/// grid of 8×8 cells a texel, none on a texel's edge or a fold.
const GRID: usize = 64;

static TWINS: shading::Module = shading::Module {
    name: "screen_probes_twins",
    source: r#"
@group(0) @binding(0) var<storage,read_write> twins:array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 let grid=64u;
 let e=(vec2<f32>(vec2(id.x%grid,id.x/grid))+.5)/f32(grid)*2.-1.;
 let d=screen_probe_direction(e);
 twins[2u*id.x]=vec4(d,0.);
 twins[2u*id.x+1u]=vec4(screen_probe_square(d),vec2<f32>(screen_probe_texel(d)));
}
"#,
    deps: &[&COMMON],
};

// Plausible defect: the shaders' map is not the one `basis` states and
// measures (a fold's sign, a swapped axis, an inverse of another map), so
// the texels the passes scatter to and sum over are not the equal-area
// texels the estimator assumes. The oracle is `basis`, in f64: at 4,096
// points of the square the shader's direction is `basis::direction`'s
// within 2e-6, its inverse returns the point within 1e-4, and the texel it
// names is the one the point lies in.
#[test]
fn the_shaders_map_is_the_basis_map() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("screen probe twins"),
        source: wgpu::ShaderSource::Wgsl(shading::compose(&[&TWINS]).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("screen probe twins"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let points = GRID * GRID;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screen probe twins"),
        size: (points * 2 * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("screen probe twins"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((points / 64) as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let words = test_support::read_words(&device, &queue, &buffer);
    let twins: &[[f32; 4]] = bytemuck::cast_slice(&words);
    for point in 0..points {
        let e = [point % GRID, point / GRID].map(|at| (at as f64 + 0.5) / GRID as f64 * 2. - 1.);
        let expected = basis::direction(e);
        let [direction, back] = [twins[2 * point], twins[2 * point + 1]];
        for axis in 0..3 {
            assert!(
                (f64::from(direction[axis]) - expected[axis]).abs() < 2e-6,
                "{e:?}: {direction:?}, not {expected:?}"
            );
        }
        assert!(
            (0..2).all(|axis| (f64::from(back[axis]) - e[axis]).abs() < 1e-4),
            "{e:?} returned as {back:?}"
        );
        let texel = e.map(|at| ((at + 1.) * basis::SIDE as f64 / 2.).floor());
        assert_eq!(
            [f64::from(back[2]), f64::from(back[3])],
            texel,
            "{e:?} lies in texel {texel:?}"
        );
    }
}
