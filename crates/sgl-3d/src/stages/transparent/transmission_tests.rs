//! Transmissive surfaces observed in real frames: the light that reaches the
//! camera through them, on a device of either binding tier.
use crate::asset::{Asset, CpuMesh, Material, Vertex};
use crate::graphics_device::BindingTier;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::{Camera, FrameInput, InstanceState, Mobility, Scene, test_support};
use glam::{DMat4, DVec3, DVec4, Mat4, Quat, Vec3};

const SIZE: [u32; 2] = [128, 128];

/// The camera at the origin looking down -Z.
fn projection() -> Mat4 {
    crate::perspective(1., 1., 0.1)
}

/// No antialiasing (and so no jitter), bloom or atmosphere; no light, and no
/// environment, so the sky is black.
fn settings() -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    }
}

/// A rectangle facing +Z on the plane z = 0, from `min` to `max` in x and y,
/// of `material`.
fn rectangle(min: [f32; 2], max: [f32; 2], material: Material) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices: [(0, 0), (1, 0), (1, 1), (0, 1)]
            .map(|(x, y)| Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: [[min[0], max[0]][x], [min[1], max[1]][y], 0.],
                normal: [0., 0., 1.],
                uv: [x as f32, 1. - y as f32],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }];
    asset.materials = vec![material];
    asset
}

/// An unlit material of linear colour `color`.
fn unlit(color: f32) -> Material {
    Material {
        base: [color, color, color, 1.],
        unlit: true,
        ..Material::default()
    }
}

/// A clear dielectric of `ior` that transmits everything behind it: white,
/// smooth, with no specular reflection (F = 0, which leaves the light it
/// transmits whole), single-sided and opaque, its coverage whole.
fn glass(ior: f32, thickness: f32, dispersion: f32) -> Material {
    Material {
        base: [1.; 4],
        metallic: 0.,
        roughness: 0.,
        ior,
        specular: 0.,
        transmission: 1.,
        thickness,
        dispersion,
        double_sided: false,
        ..Material::default()
    }
}

/// An unlit backdrop on the plane z = `depth`, white on the side of `edge`
/// (x, or y where `vertical` is false) below it and black above.
fn backdrop(depth: f32, edge: f32, vertical: bool) -> Vec<(Asset, Mat4)> {
    let [white, black] = if vertical {
        [([-40., -40.], [edge, 40.]), ([edge, -40.], [40., 40.])]
    } else {
        [([-40., -40.], [40., edge]), ([-40., edge], [40., 40.])]
    };
    let at = Mat4::from_translation(Vec3::Z * depth);
    vec![
        (rectangle(white.0, white.1, unlit(1.)), at),
        (rectangle(black.0, black.1, unlit(0.)), at),
    ]
}

/// The binding tier of `device` and the composed frame's texels, linear
/// RGBA, after one frame of `content` (each asset posed), seen from the
/// origin down -Z.
fn composed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    content: Vec<(Asset, Mat4)>,
) -> (BindingTier, Vec<[f32; 4]>) {
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: projection(),
        eye: Vec3::ZERO,
    });
    composed_under(device, queue, content, &input)
}

/// The same production frame under supplied lighting.
fn composed_under(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    content: Vec<(Asset, Mat4)>,
    input: &FrameInput,
) -> (BindingTier, Vec<[f32; 4]>) {
    composed_with(device, queue, content, input, &settings())
}

/// The same production frame under supplied lighting and `settings`.
fn composed_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    content: Vec<(Asset, Mat4)>,
    input: &FrameInput,
    settings: &Settings,
) -> (BindingTier, Vec<[f32; 4]>) {
    let mut renderer = TestRenderer::for_test(device, queue, SIZE, settings);
    let mut scene = Scene::new(device, queue);
    for (asset, pose) in content {
        let model = scene.add_asset(device, queue, asset).unwrap().model;
        let state = InstanceState {
            pose,
            ..InstanceState::new(model)
        };
        scene
            .add_instance(device, queue, state, Mobility::Static)
            .unwrap();
    }
    let output = crate::view::targets::target(device, "transmission", SIZE, gbuffer::COLOR);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        &mut scene,
        input,
        settings,
        &output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(&mut scene);
    let bytes = test_support::read(device, queue, renderer.targets().composite.texture(), 8);
    let texels = bytes
        .chunks_exact(8)
        .map(|texel| std::array::from_fn(|channel| test_support::half(&texel[channel * 2..])))
        .collect();
    (renderer.binding_tier(), texels)
}

/// A device at S3D-1's floor, WebGPU's default limits, which takes the Basic
/// binding tier; none without a GPU.
fn floor_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = test_support::adapter()?;
    Some(
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap(),
    )
}

// Plausible defects: transmitted light not attenuated, attenuated by the
// thickness without the instance's scale, by a wrong coefficient (inverted,
// another logarithm), or a channel whose attenuation colour is 0 passing
// light or turning into NaN, even over a short path; or, below the Extended
// tier, the blend passing another share than the transmitted light carries.
// The oracle is KHR_materials_volume's Beer-Lambert law (Khronos glTF
// acfcbe65, README 148-168): after x metres a channel of attenuation colour
// c at attenuation distance d passes c^(x / d) of white light, none where c
// is 0 and x is above 0. A glass of IOR 1 (no bend), posed at scale 2, of
// attenuation colour (0.5, 0.25, 0), is crossed at normal incidence in
// front of an unlit white backdrop: at thickness 0.25 (x = 0.5 m) and
// d = 0.5 m, x / d = 1, and at thickness 0.25 and d = 10 m, x / d = 0.05,
// where a zero channel taken as f32's least normal would still pass 0.013.
// The frame behind it holds c^(x / d) on each channel where the copy holds
// the frame (Extended), and on the Basic tier, which blends the light behind
// it through unrefracted, their mean on every channel.
#[test]
fn transmitted_light_is_attenuated_by_beer_lambert() {
    let colour = [0.5f32, 0.25, 0.];
    let content = |distance: f32| {
        let mut slab = glass(1., 0.25, 0.);
        slab.attenuation_distance = distance;
        slab.attenuation_color = colour;
        let pose =
            Mat4::from_scale_rotation_translation(Vec3::splat(2.), Quat::IDENTITY, -3. * Vec3::Z);
        let mut content = vec![(rectangle([-0.5, -0.5], [0.5, 0.5], slab), pose)];
        content.push((
            rectangle([-40., -40.], [40., 40.], unlit(1.)),
            Mat4::from_translation(-8. * Vec3::Z),
        ));
        content
    };
    let devices = [test_support::device(), floor_device()];
    for (device, queue) in devices.into_iter().flatten() {
        for distance in [0.5, 10.] {
            let (tier, texels) = composed(&device, &queue, content(distance));
            let centre = texels[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize];
            let passed = colour.map(|c| c.powf(0.5 / distance));
            let mean = passed.iter().sum::<f32>() / 3.;
            let expected = match tier {
                BindingTier::Extended => passed,
                BindingTier::Basic => [mean; 3],
            };
            for channel in 0..3 {
                assert!(
                    centre[channel].is_finite()
                        && (centre[channel] - expected[channel]).abs() <= 5e-3,
                    "{tier:?}, d {distance}: channel {channel} passes {}, Beer-Lambert's {}",
                    centre[channel],
                    expected[channel]
                );
            }
        }
    }
}

/// Where a view ray through frame position `pixel` (in texels, +Y down)
/// that refracts into a glass on the plane z = `glass`, of `ior`, and
/// crosses `thickness` metres of it, leaves it, projected back onto the
/// frame: the frame position it shows, by Snell's law in f64 through the
/// camera's projection. three.js r185, whose model this is, takes the light
/// behind a transmissive surface from where the refracted ray leaves its
/// volume (getVolumeTransmissionRay).
fn refracted(pixel: [f64; 2], glass: f64, ior: f64, thickness: f64) -> [f64; 2] {
    let projection = DMat4::from_cols_array(&projection().to_cols_array().map(f64::from));
    let ndc = [
        pixel[0] / f64::from(SIZE[0]) * 2. - 1.,
        1. - pixel[1] / f64::from(SIZE[1]) * 2.,
    ];
    let far = projection.inverse() * DVec4::new(ndc[0], ndc[1], 0.5, 1.);
    let direction = (far.truncate() / far.w).normalize();
    let entry = direction * (glass / direction.z);
    let normal = DVec3::Z;
    let eta = 1. / ior;
    let cosine = -normal.dot(direction);
    let k = 1. - eta * eta * (1. - cosine * cosine);
    let refracted = eta * direction + (eta * cosine - k.sqrt()) * normal;
    let exit = projection * (entry + refracted * thickness).extend(1.);
    [
        (exit.x / exit.w * 0.5 + 0.5) * f64::from(SIZE[0]),
        (0.5 - exit.y / exit.w * 0.5) * f64::from(SIZE[1]),
    ]
}

/// Where `values`, a line of texels from white to black, crosses one half,
/// between texel centres by linear interpolation; a texel's centre is its
/// index plus one half.
fn crossing(values: &[f32]) -> f64 {
    let at = values
        .windows(2)
        .position(|pair| pair[0] >= 0.5 && pair[1] < 0.5)
        .expect("the line crosses one half");
    let (a, b) = (f64::from(values[at]), f64::from(values[at + 1]));
    at as f64 + 0.5 + (a - 0.5) / (a - b)
}

/// The frame position in [low, high] whose refracted exit, by `shown` (its
/// coordinate along the line), lies at `target`, by bisection.
fn solve(shown: impl Fn(f64) -> f64, target: f64, [mut low, mut high]: [f64; 2]) -> f64 {
    for _ in 0..60 {
        let middle = (low + high) / 2.;
        if (shown(middle) < target) == (shown(low) < target) {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) / 2.
}

/// Where, along the frame's middle row (`vertical`) or column, an edge of
/// the backdrop is seen through a glass of `ior`, `thickness` and
/// `dispersion` 3 m ahead, by channel, and where Snell's law puts it for
/// each IOR of `iors`, on the default device; none without a GPU or on the
/// Basic tier, which refracts nothing.
fn edges(
    vertical: bool,
    (ior, thickness, dispersion): (f32, f32, f32),
    iors: [f64; 3],
) -> Option<[(f64, f64); 3]> {
    let (device, queue) = test_support::device()?;
    // The backdrop 9 m ahead, its edge where it shows about two thirds of the
    // way out from the middle without the glass.
    let edge = if vertical { 3. } else { -3. };
    let line = |texels: &[[f32; 4]], channel: usize| -> Vec<f32> {
        let middle = (SIZE[0] / 2) as usize;
        let width = SIZE[0] as usize;
        let values = (0..width).map(|at| {
            let (x, y) = if vertical { (at, middle) } else { (middle, at) };
            texels[y * width + x][channel]
        });
        // White below the edge, black above: along +X, or along -Y downward.
        let mut values: Vec<f32> = values.collect();
        if !vertical {
            values.reverse();
        }
        values
    };
    let (_, without) = composed(&device, &queue, backdrop(-9., edge, vertical));
    let mut content = backdrop(-9., edge, vertical);
    content.push((
        rectangle([-2.5, -2.5], [2.5, 2.5], glass(ior, thickness, dispersion)),
        Mat4::from_translation(-3. * Vec3::Z),
    ));
    let (tier, through) = composed(&device, &queue, content);
    if tier == BindingTier::Basic {
        eprintln!("skipping: the Basic tier refracts nothing");
        return None;
    }
    let size = f64::from(SIZE[0]);
    let middle = f64::from(SIZE[0] / 2) + 0.5;
    Some([0, 1, 2].map(|channel| {
        let mut shown_at = crossing(&line(&without, channel));
        let mut seen = crossing(&line(&through, channel));
        if !vertical {
            // Back from the reversed column to frame rows.
            shown_at = size - shown_at;
            seen = size - seen;
        }
        let along = |position: f64| {
            let pixel = if vertical {
                [position, middle]
            } else {
                [middle, position]
            };
            refracted(pixel, -3., iors[channel], f64::from(thickness))[usize::from(!vertical)]
        };
        // The edge lies right of the middle, or below it.
        (seen, solve(along, shown_at, [middle, size]))
    }))
}

// Plausible defects: the refracted ray bends the wrong way (the IOR where
// its reciprocal belongs) or not at all, about the wrong normal, without the
// thickness, or its exit projects through another transform than raster's
// (a flipped Y, a half-texel offset). The oracle is Snell's law and the
// camera's projection in f64, with the edge's position in the frame behind
// the glass measured without it: the edge of a backdrop 9 m ahead, seen
// through a glass of IOR 1.5 and 3 m thick 3 m ahead, lies where the
// refracted ray from that pixel leaves the glass over the edge, on a row and
// on a column, to a third of a texel. Without a bend it would lie about
// 8 texels nearer the middle.
#[test]
fn a_refracted_edge_lies_where_snells_law_puts_it() {
    for vertical in [true, false] {
        let Some(edges) = edges(vertical, (1.5, 3., 0.), [1.5; 3]) else {
            return;
        };
        for (channel, (seen, expected)) in edges.into_iter().enumerate() {
            assert!(
                (seen - expected).abs() <= 1. / 3.,
                "vertical {vertical}, channel {channel}: the edge is seen at {seen}, Snell's law puts it at {expected}"
            );
        }
    }
}

// Plausible defects: dispersion spreads the channels' IORs by another
// amount than KHR_materials_dispersion defines, spreads them the wrong way
// or not at all, or, past the point where the red channel's IOR would fall
// below 1, refracts it into total internal reflection, a NaN. The oracle is
// KHR's definition of dispersion as 20 over the Abbe number (Khronos glTF
// acfcbe65, KHR_materials_dispersion README 55-73, 126-135): the blue to red
// IOR spread is (ior - 1) / V, red at ior minus half of it and blue at ior
// plus half, red clamped to 1, and Snell's law for each. At dispersion 10 a
// glass of IOR 1.5 refracts red at 1.375 and blue at 1.625; at 120 red falls
// to 0, clamped to 1, unbent (not the record's 0, an infinite IOR), and blue
// rises to 3.
#[test]
fn dispersion_refracts_each_channel_at_its_own_ior() {
    for (dispersion, iors) in [(10., [1.375, 1.5, 1.625]), (120., [1., 1.5, 3.])] {
        let Some(edges) = edges(true, (1.5, 3., dispersion), iors) else {
            return;
        };
        for (channel, (seen, expected)) in edges.into_iter().enumerate() {
            assert!(
                seen.is_finite() && (seen - expected).abs() <= 1. / 3.,
                "dispersion {dispersion}, channel {channel}: the edge is seen at {seen}, Snell's law at IOR {} puts it at {expected}",
                iors[channel]
            );
        }
    }
}

// Plausible defects: below the Extended tier a transmissive surface's blend
// passes another share of the light behind it than its transmission carries
// (none, as an opaque surface, or more), or adds light of its own. The
// oracle is physics: a surface of IOR 1 with no specular reflection, no
// thickness and whole transmission, white, bends, reflects and absorbs
// nothing, so on the Basic tier, which blends the light behind it through
// unrefracted, the frame behind it is as it is without it, texel for texel.
#[test]
fn an_index_matched_surface_is_invisible_on_the_basic_tier() {
    let Some((device, queue)) = floor_device() else {
        return;
    };
    let (_, without) = composed(&device, &queue, backdrop(-9., 3., true));
    let mut content = backdrop(-9., 3., true);
    content.push((
        rectangle([-2.5, -2.5], [2.5, 2.5], glass(1., 0., 0.)),
        Mat4::from_translation(-3. * Vec3::Z),
    ));
    let (tier, through) = composed(&device, &queue, content);
    assert_eq!(tier, BindingTier::Basic);
    for (at, (a, b)) in without.iter().zip(&through).enumerate() {
        for channel in 0..3 {
            assert!(
                (a[channel] - b[channel]).abs() <= 1e-3,
                "texel {at} channel {channel}: {} through the surface, {} without it",
                b[channel],
                a[channel]
            );
        }
    }
}

// Plausible defects: the transparent stage copies the composed frame in
// frames that show no transmissive material, a cost the issue rules out,
// before the first that shows one or after it, once the copy is allocated;
// or does not copy it in one that does. The oracle is the requirement,
// observed in the GPU timings of the frames' passes: a frame that shows a
// blended surface but no transmissive one, which lies behind the camera,
// times no `transmission copy` pass, the same scene seen the other way,
// showing the transmissive surface, times one, and the first view again
// times none.
#[test]
fn the_frame_is_copied_only_where_a_transmissive_surface_shows() {
    let Some((device, queue)) = test_support::device_choosing(|adapter| {
        crate::graphics_device::features(adapter)
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY)
    }) else {
        return;
    };
    let Some(mut timing) = crate::timing::GpuTiming::new(&device, &queue) else {
        eprintln!("skipping: the adapter has no timestamp queries");
        return;
    };
    let settings = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    if renderer.binding_tier() == BindingTier::Basic {
        eprintln!("skipping: the Basic tier makes no copy");
        return;
    }
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(
            &device,
            &queue,
            rectangle([-1., -1.], [1., 1.], glass(1.5, 0.1, 0.)),
        )
        .unwrap()
        .model;
    let state = InstanceState {
        pose: Mat4::from_translation(-3. * Vec3::Z),
        ..InstanceState::new(model)
    };
    scene
        .add_instance(&device, &queue, state, Mobility::Static)
        .unwrap();
    // A coverage-blended pane 3 m behind the camera, seen from both sides.
    let pane = Material {
        alpha: crate::AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
        base: [0.5, 0.5, 0.5, 0.5],
        double_sided: true,
        ..Material::default()
    };
    let model = scene
        .add_asset(&device, &queue, rectangle([-1., -1.], [1., 1.], pane))
        .unwrap()
        .model;
    let state = InstanceState {
        pose: Mat4::from_translation(3. * Vec3::Z),
        ..InstanceState::new(model)
    };
    scene
        .add_instance(&device, &queue, state, Mobility::Static)
        .unwrap();
    let output = crate::view::targets::target(&device, "transmission", SIZE, gbuffer::COLOR);
    // Whether a frame facing `facing` timed a `transmission copy` pass:
    // its timings are read back once it completes, a resolve and a map
    // later, within a few polls.
    let mut copied = |facing: Quat| {
        let input = FrameInput::new(Camera {
            view: Mat4::from_quat(facing),
            projection: projection(),
            eye: Vec3::ZERO,
        });
        let _ = timing.begin_frame(&device, &queue);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            &settings,
            &output,
            Some(&timing),
        );
        queue.submit([encoder.finish()]);
        timing.submitted(&queue);
        renderer.finish_frame(&mut scene);
        for _ in 0..8 {
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if let Some(frame) = timing.begin_frame(&device, &queue).next_back() {
                return frame
                    .passes
                    .iter()
                    .any(|pass| pass.name == "transmission copy");
            }
        }
        panic!("the frame's timings did not complete");
    };
    let away = Quat::from_rotation_y(std::f32::consts::PI);
    for (frame, facing, shows) in [
        (1, away, false),
        (2, Quat::IDENTITY, true),
        (3, away, false),
    ] {
        assert_eq!(
            copied(facing),
            shows,
            "frame {frame}, which shows a transmissive surface: {shows}"
        );
    }
}

// Plausible defects: a masked transmissive material, drawn with the blended
// surfaces, keeps the texels it cuts out, or cuts out others. The oracle is
// glTF's MASK: a texel below the cutoff is not the surface. A grey glass of
// IOR 1, its base map's left half cut out (`test_support::masked`), in front
// of a white backdrop, passes the backdrop whole on its left (no surface)
// and its grey diffuse colour's share on its right, 0.5 of it.
#[test]
fn a_masked_transmissive_surface_cuts_out_its_texels() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut pane = glass(1., 0., 0.);
    pane.base = [0.5, 0.5, 0.5, 1.];
    let pane = test_support::masked(rectangle([-1., -1.], [1., 1.], pane), 0.5);
    let content = vec![
        (pane, Mat4::from_translation(-3. * Vec3::Z)),
        (
            rectangle([-40., -40.], [40., 40.], unlit(1.)),
            Mat4::from_translation(-8. * Vec3::Z),
        ),
    ];
    let (tier, texels) = composed(&device, &queue, content);
    if tier == BindingTier::Basic {
        eprintln!("skipping: the Basic tier blends transmission through");
        return;
    }
    // The pane spans 1 m either side of the middle at 3 m, about 39 texels
    // (64 / 3 × cot(0.5)); columns 54 and 74 lie a quarter of a metre either
    // side of the middle, on its cut-out and its kept half.
    let row = (SIZE[1] / 2) as usize;
    let at = |column: usize| texels[row * SIZE[0] as usize + column][0];
    for (column, expected) in [(54, 1.), (74, 0.5)] {
        let value = at(column);
        assert!(
            (value - expected).abs() <= 5e-3,
            "column {column}: {value} passes, expected {expected}"
        );
    }
}

// Defect: the sheen dims reflected base light but refracted base light
// bypasses it. KHR_materials_sheen layers over the whole base. A white
// furnace must therefore stay white when a white sheen covers a lossless
// transmissive base: the sheen reflects what the base no longer transmits.
// Uniform hemisphere irradiance PI gives unit incident radiance in front;
// an unlit white backdrop supplies unit light behind. No specular, coat,
// attenuation or emission contributes. This tests the real blended shader
// and its coverage on Extended's sampled copy and Basic's destination blend.
// Lobe tests cannot catch the separate refraction term bypassing the layer.
#[test]
fn a_sheen_keeps_refracted_light_within_a_white_furnace() {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: projection(),
        eye: Vec3::ZERO,
    });
    input.hemisphere_light = crate::HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: std::f32::consts::PI,
    };
    let content = |nv: f32, sheen: f32, behind: f32, transmission: f32| {
        let mut pane = glass(1., 0., 0.);
        pane.transmission = transmission;
        pane.sheen_color = [sheen; 3];
        pane.sheen_roughness = 0.5;
        let pose = Mat4::from_rotation_translation(Quat::from_rotation_y(nv.acos()), -3. * Vec3::Z);
        vec![
            (rectangle([-2., -2.], [2., 2.], pane), pose),
            (
                rectangle([-40., -40.], [40., 40.], unlit(behind)),
                Mat4::from_translation(-8. * Vec3::Z),
            ),
        ]
    };
    for (device, queue) in [test_support::device(), floor_device()]
        .into_iter()
        .flatten()
    {
        for nv in [0.2, 0.5, 1.] {
            let observe = |sheen, behind, transmission| {
                let (tier, texels) = composed_under(
                    &device,
                    &queue,
                    content(nv, sheen, behind, transmission),
                    &input,
                );
                (tier, texels[(SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize])
            };
            let (tier, bare) = observe(0., 1., 1.);
            let (_, reflected) = observe(1., 0., 1.);
            let (_, layered) = observe(1., 1., 1.);
            let (_, opaque) = observe(0., 0., 0.);
            assert!(
                reflected[..3].iter().all(|&value| value > 0.01),
                "{tier:?}, N.V {nv}: no sheen light: {reflected:?}"
            );
            for channel in 0..3 {
                assert!(
                    (opaque[channel] - 1.).abs() <= 0.005,
                    "{tier:?}, N.V {nv}: diffuse furnace control is not white: {opaque:?}"
                );
                assert!(
                    (bare[channel] - 1.).abs() <= 0.005,
                    "{tier:?}, N.V {nv}: bare pane loses furnace light: {bare:?}"
                );
                assert!(
                    (layered[channel] - 1.).abs() <= 0.005,
                    "{tier:?}, N.V {nv}: sheen and refraction gain or lose furnace light: {layered:?}, sheen alone {reflected:?}"
                );
            }
        }
    }
}

// Plausible defect: an infinite composed-frame texel, which RGBA16F holds
// where radiance passed its range on a backend that rounds overflow to
// infinity (#464), entering the transmission copy, whose downsample filters
// infinity into infinity or NaN at every level and whose bicubic sample,
// level mix and tint then make NaN of it (infinity minus infinity, 0 times
// infinity) in the light a transmissive surface blends into the composite,
// before exposure, TAA history and post read it. Oracles: RD-4's finite
// output at every level of the copy, and the scene colour contract: the
// first level holds the composed frame read within 65504, each finite
// texel as it is.
#[test]
fn an_infinite_composed_texel_leaves_every_level_of_the_copy_finite() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [24u32, 20];
    let inf = f32::INFINITY;
    let infinite = [
        ([3, 4], [inf, inf, inf]),
        ([11, 9], [inf, 0.5, 0.25]),
        ([20, 2], [0.25, inf, 0.5]),
        ([0, 19], [0.5, 0.25, inf]),
    ];
    let texels: Vec<_> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
        .map(|texel| {
            let [r, g, b] = infinite
                .iter()
                .find(|(at, _)| *at == texel)
                .map_or([0.2, 0.1, 0.05], |(_, color)| *color);
            [r, g, b, 1.]
        })
        .collect();
    let composed = test_support::hdr_texture(&device, &queue, size, &texels);
    let mut transmission =
        super::transmission::Transmission::new(&crate::view::compile::Creator::now(&device)).now();
    let mut encoder = device.create_command_encoder(&Default::default());
    let copy = transmission
        .encode(&device, &mut encoder, &composed, None)
        .texture()
        .clone();
    queue.submit([encoder.finish()]);
    for level in 0..copy.mip_level_count() {
        let bytes = test_support::read_mip(&device, &queue, &copy, level);
        let non_finite = bytes
            .chunks_exact(2)
            .filter(|value| u16::from_le_bytes([value[0], value[1]]) & 0x7c00 == 0x7c00)
            .count();
        assert_eq!(non_finite, 0, "level {level}: non-finite channels");
        if level == 0 {
            for (index, texel) in texels.iter().enumerate() {
                for (channel, &value) in texel.iter().enumerate() {
                    // The uploaded binary16, +infinity as 65504 (0x7bff).
                    let expected = test_support::to_half(value).min(0x7bff);
                    let at = index * 8 + channel * 2;
                    let actual = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                    assert_eq!(actual, expected, "level 0, texel {index} channel {channel}");
                }
            }
        }
    }
}

// Plausible defects (#1060): a level the copy reduces in workgroup memory
// holding something other than three.js's filter of the level above it: a
// 2x2 mean taken where the level above has an odd side (its last row or
// column dropped, every texel shifted), a tap or a mean crossing a
// workgroup's tile or reading a tile's memory beyond the frame's edge, a
// level no dispatch writes; or the copy going back to a pass a level.
// Oracles: three.js's filter, each level's texel the level above (as read
// back) sampled bilinearly at the texel's centre, edges clamped, worked on
// the CPU; and the grouping rule counted by hand, a level after the first
// joining the one above while that has even sides, four at most: 200x88
// (100x44, 50x22, 25x11 | 12x5 | 6x2, 3x1 | 1x1) four dispatches for its
// seven further levels, 37x21 (18x10, 9x5 | 4x2, 2x1 | 1x1) three for
// five, 256x256 two for eight. The levels span many of a dispatch's
// 8-texel tiles, the last ones partly.
#[test]
fn every_level_of_the_copy_is_the_level_above_filtered_at_its_texel_centres() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut transmission =
        super::transmission::Transmission::new(&crate::view::compile::Creator::now(&device)).now();
    for (size, dispatches) in [([200u32, 88], 4), ([37, 21], 3), ([256, 256], 2)] {
        // Unrelated texels in 0..1: a misplaced tap reads another value.
        let mut state = 0x2545_f491_u32;
        let texels: Vec<[f32; 4]> = (0..size[0] * size[1])
            .map(|_| {
                let mut channel = || {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 8) as f32 / (1u32 << 24) as f32
                };
                [channel(), channel(), channel(), 1.]
            })
            .collect();
        let composed = test_support::hdr_texture(&device, &queue, size, &texels);
        let mut encoder = device.create_command_encoder(&Default::default());
        let copy = transmission
            .encode(&device, &mut encoder, &composed, None)
            .texture()
            .clone();
        queue.submit([encoder.finish()]);
        assert_eq!(
            transmission.dispatch_count(),
            Some(dispatches),
            "{size:?}: dispatches"
        );
        let level = |level: u32| -> Vec<f32> {
            test_support::read_mip(&device, &queue, &copy, level)
                .chunks_exact(2)
                .map(test_support::half)
                .collect()
        };
        let mut above = level(0);
        for index in 1..copy.mip_level_count() {
            let [wide, high] = size.map(|side| (side >> (index - 1)).max(1) as usize);
            let [width, height] = size.map(|side| (side >> index).max(1) as usize);
            let below = level(index);
            assert_eq!(below.len(), width * height * 4, "{size:?} level {index}");
            // Where the level above is twice this one, every tap lies
            // midway between texels, exact in any filter; elsewhere a
            // device may weigh a tap in 256ths.
            let tolerance = if wide % 2 == 0 && high % 2 == 0 {
                0.002
            } else {
                0.01
            };
            // The texels about `at` of `side` texels above, and its part
            // of the way from the first to the second.
            let taps = |at: usize, side: usize, above: usize| {
                let u = (at as f32 + 0.5) / side as f32 * above as f32 - 0.5;
                let low = u.floor();
                let clamp = |texel: f32| texel.clamp(0., above as f32 - 1.) as usize;
                ([clamp(low), clamp(low + 1.)], u - low)
            };
            for y in 0..height {
                let (rows, v) = taps(y, height, high);
                for x in 0..width {
                    let (columns, u) = taps(x, width, wide);
                    for channel in 0..4 {
                        let texel = |x: usize, y: usize| above[(y * wide + x) * 4 + channel];
                        let row =
                            |y: usize| texel(columns[0], y) * (1. - u) + texel(columns[1], y) * u;
                        let expected = row(rows[0]) * (1. - v) + row(rows[1]) * v;
                        let actual = below[(y * width + x) * 4 + channel];
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "{size:?} level {index} texel ({x}, {y}) channel {channel}: \
                             {actual}, the filter gives {expected}"
                        );
                    }
                }
            }
            above = below;
        }
    }
}

/// The frame column, in texels, at which a world point `x` metres right of
/// the view axis and `depth` metres ahead shows, through the camera's
/// projection in f64.
fn column(x: f64, depth: f64) -> f64 {
    let projection = DMat4::from_cols_array(&projection().to_cols_array().map(f64::from));
    let clip = projection * DVec4::new(x, 0., -depth, 1.);
    (clip.x / clip.w * 0.5 + 0.5) * f64::from(SIZE[0])
}

/// How far, in texels, a sample of the frame behind a smooth transmissive
/// surface of IOR 1.5 or more must lie from an edge in that frame to hold
/// one side's value alone. Such a surface reads the copy between its levels
/// 0 and 1 (its roughness floor of 0.045 times log2 of the frame's 128
/// texels is level 0.3). Level 1's cubic B-spline spans two of its texels
/// either side of the sample, four of the frame's; its 2x2 box adds one,
/// and raster's coverage of the edge half of one.
const FILTERED: f64 = 6.;

// Plausible defect: the frame behind a transmissive surface read where its
// refracted ray leaves the volume whatever the copy holds there, so an
// opaque object in front of the surface, which no light through the surface
// crossed, shows inside it beside its own silhouette (three.js r185 samples
// without a depth comparison); or a rejection that ignores depth and unbends
// what lies behind the surface too. The oracle is the scene's geometry and
// Snell's law: a white backdrop 12 m ahead seen through a glass of IOR 1.5
// and 6 m thick 1 m ahead that fills the frame, with a black unlit pillar
// whose edges show 20 and 44 texels right of the middle. In front of the
// glass (0.5 m ahead) the pillar hides its own columns and nothing else: a
// texel beside them whose refracted ray leaves the glass over the pillar
// (the ray bends by 16 to 18 texels there) holds the backdrop's white, as
// does one whose ray leaves clear of it, with each channel refracted apart
// (dispersion) as with one ray. Behind the glass (3 m ahead, six times as
// far from the axis, so over the same columns of the frame behind) the
// first kind show it, black, where Snell's law puts it. Texels whose own
// position or exit lies within the copy's filter of the pillar's edges are
// not judged: the filter still mixes the two sides there.
#[test]
fn an_opaque_surface_in_front_of_a_transmissive_one_is_not_seen_through_it() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (glass_depth, thickness) = (1., 6.);
    // The pillar's edges in the frame, as shares of its half width, and so
    // in metres from the view axis a metre ahead.
    let edges = [20., 44.].map(|texels: f32| texels / 64. * 0.5f32.tan());
    let content = |pillar: f32, dispersion: f32| {
        vec![
            (
                rectangle([-40., -40.], [40., 40.], unlit(1.)),
                Mat4::from_translation(-12. * Vec3::Z),
            ),
            (
                rectangle([-2.5, -2.5], [2.5, 2.5], glass(1.5, thickness, dispersion)),
                Mat4::from_translation(-glass_depth * Vec3::Z),
            ),
            (
                rectangle(
                    [edges[0] * pillar, -40.],
                    [edges[1] * pillar, 40.],
                    unlit(0.),
                ),
                Mat4::from_translation(-pillar * Vec3::Z),
            ),
        ]
    };
    let footprint = edges.map(|edge| column(f64::from(edge), 1.));
    let within = |at: f64, margin: f64| at > footprint[0] + margin && at < footprint[1] - margin;
    let beside = |at: f64, margin: f64| at < footprint[0] - margin || at > footprint[1] + margin;
    let width = SIZE[0] as usize;
    for (dispersion, iors) in [(0., [1.5; 3]), (10., [1.375, 1.5, 1.625])] {
        let (tier, front) = composed(&device, &queue, content(0.5, dispersion));
        if tier == BindingTier::Basic {
            eprintln!("skipping: the Basic tier refracts nothing");
            return;
        }
        let (_, behind) = composed(&device, &queue, content(3., dispersion));
        let mut over = 0;
        for at in 0..front.len() {
            let (x, y) = (at % width, at / width);
            let centre = [x as f64 + 0.5, y as f64 + 0.5];
            for channel in 0..3 {
                let exit = refracted(
                    centre,
                    -f64::from(glass_depth),
                    iors[channel],
                    f64::from(thickness),
                )[0];
                // In front of the glass the pillar hides its own columns;
                // beside them a texel holds the backdrop, read at its own
                // position where its ray leaves over the pillar and at the
                // exit where that is clear of it.
                let front_of = if within(centre[0], 1.) {
                    Some(0.)
                } else if beside(centre[0], FILTERED)
                    && (within(exit, 1.) || beside(exit, FILTERED))
                {
                    Some(1.)
                } else {
                    None
                };
                // Behind the glass it shows wherever a ray leaves over it.
                let behind_it = if within(exit, FILTERED) {
                    Some(0.)
                } else if beside(exit, FILTERED) {
                    Some(1.)
                } else {
                    None
                };
                over += usize::from(front_of == Some(1.) && behind_it == Some(0.));
                for (seen, expected, place) in [
                    (front[at][channel], front_of, "in front of"),
                    (behind[at][channel], behind_it, "behind"),
                ] {
                    let Some(expected) = expected else {
                        continue;
                    };
                    assert!(
                        (seen - expected).abs() <= 5e-3,
                        "dispersion {dispersion}, texel ({x}, {y}) channel {channel}, whose ray leaves the glass at column {exit}: {seen} with the pillar {place} the glass, expected {expected}"
                    );
                }
            }
        }
        assert!(
            over > 600,
            "dispersion {dispersion}: the fixture puts {over} refracted exits over the pillar"
        );
    }
}

// Plausible defects: an exit point at or behind the eye's plane projected
// as if in front of it, whose division by a negative w mirrors the frame
// through its centre and by a w of 0 is infinite, a NaN once filtered. A
// shading normal that faces away from the view refracts the ray back toward
// the eye, and a thickness beyond the surface's distance carries it past.
// The oracle is the fallback's definition and RD-4: a glass 3 m ahead whose
// vertex normals face away from the camera, 5 m thick, puts every exit
// point about 2 m behind the eye, so each texel reads the frame behind it
// unrefracted, and the backdrop's edge shows where it does without the
// glass (mirrored, its white half would lie on the other side); and at
// thicknesses about 3 m, where the exit points cross the eye's plane over
// the frame, every texel is finite and within the backdrop's range.
#[test]
fn an_exit_point_behind_the_eye_reads_the_frame_unrefracted() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let content = |thickness: f32| {
        let mut pane = rectangle([-2.5, -2.5], [2.5, 2.5], glass(1.5, thickness, 0.));
        for vertex in &mut pane.meshes[0].vertices {
            vertex.normal = [0., 0., -1.];
        }
        let mut content = backdrop(-9., 3., true);
        content.push((pane, Mat4::from_translation(-3. * Vec3::Z)));
        content
    };
    let (_, without) = composed(&device, &queue, backdrop(-9., 3., true));
    let (tier, through) = composed(&device, &queue, content(5.));
    if tier == BindingTier::Basic {
        eprintln!("skipping: the Basic tier refracts nothing");
        return;
    }
    let edge = column(3., 9.);
    let width = SIZE[0] as usize;
    let mut compared = 0;
    for (at, (a, b)) in without.iter().zip(&through).enumerate() {
        if ((at % width) as f64 + 0.5 - edge).abs() < FILTERED {
            continue;
        }
        for channel in 0..3 {
            assert!(
                (a[channel] - b[channel]).abs() <= 5e-3,
                "texel ({}, {}) channel {channel}: {} through the glass, {} without it",
                at % width,
                at / width,
                b[channel],
                a[channel]
            );
        }
        compared += 1;
    }
    // All but the columns within the filter of the edge.
    assert!(compared >= (width - 13) * SIZE[1] as usize);
    for thickness in [2.9, 3., 3.05, 3.2] {
        let (_, crossing) = composed(&device, &queue, content(thickness));
        for (at, texel) in crossing.iter().enumerate() {
            assert!(
                texel[..3]
                    .iter()
                    .all(|value| value.is_finite() && (-1e-3..=1.005).contains(value)),
                "thickness {thickness}, texel ({}, {}): {texel:?}",
                at % width,
                at / width
            );
        }
    }
}

// Plausible defect: a transmissive surface's fog scattering light over one
// share of its pixel on every channel, its coverage less the mean of what
// it passes, while the copy's light, which already holds the fog in front
// of the surface, joins by each channel's own share: a red glass then
// counts that fog 1 2/3 times in red and 2/3 of once in green and blue, and
// dense fog in front of it turns red. The oracle is the fog itself, seen
// two other ways in the same frame: a channel the glass passes whole (base
// 1, no reflection, IOR 1, no thickness) is the frame without the glass,
// fog and all, and a channel it passes nothing of (base 0) is an opaque
// black surface in its place, which shows the fog in front of it alone. A
// white backdrop 8 m ahead and the glass 3 m ahead stand in a uniform white
// medium lit by a white hemisphere; red, cyan, clear and black glasses
// cover every channel both ways.
#[test]
fn fog_in_front_of_a_tinted_transmissive_surface_keeps_its_colour() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: projection(),
        eye: Vec3::ZERO,
    });
    input.hemisphere_light = crate::HemisphereLight {
        sky_color: [1.; 3],
        ground_color: [1.; 3],
        intensity: 1.,
    };
    input.atmosphere = true;
    input.fog = crate::Fog {
        density: 0.25,
        ambient: 1.,
        anisotropy: 0.,
        ..crate::Fog::default()
    };
    let settings = Settings {
        atmosphere: true,
        ..settings()
    };
    let centre = (SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize;
    let observe = |pane: Option<Material>| {
        let mut content = vec![(
            rectangle([-40., -40.], [40., 40.], unlit(1.)),
            Mat4::from_translation(-8. * Vec3::Z),
        )];
        content.extend(pane.map(|pane| {
            (
                rectangle([-2.5, -2.5], [2.5, 2.5], pane),
                Mat4::from_translation(-3. * Vec3::Z),
            )
        }));
        let (tier, texels) = composed_with(&device, &queue, content, &input, &settings);
        (tier, texels[centre])
    };
    let (tier, without) = observe(None);
    if tier == BindingTier::Basic {
        eprintln!("skipping: the Basic tier blends one share of every channel through");
        return;
    }
    let (_, black) = observe(Some(unlit(0.)));
    // The fixture discriminates: the fog in front of the glass is a large
    // share of what shows, and the frame behind it is brighter still.
    assert!(
        black[..3].iter().all(|&fog| fog > 0.1)
            && (0..3).all(|channel| without[channel] > black[channel] + 0.1),
        "fog in front of the glass {black:?}, the frame without it {without:?}"
    );
    for base in [[1., 0., 0.], [0., 1., 1.], [1., 1., 1.], [0., 0., 0.]] {
        let mut pane = glass(1., 0., 0.);
        pane.base = [base[0], base[1], base[2], 1.];
        let (_, seen) = observe(Some(pane));
        for channel in 0..3 {
            let expected = if base[channel] == 1. { without } else { black }[channel];
            assert!(
                (seen[channel] - expected).abs() <= 0.01 * expected,
                "glass {base:?}, channel {channel}: {} shows; the frame without it holds {}, a black surface in its place {}",
                seen[channel],
                without[channel],
                black[channel]
            );
        }
    }
}
