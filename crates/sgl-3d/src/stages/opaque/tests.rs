//! The opaque stage through the real stage: its two forms, and the motion
//! it records.
use crate::asset::{CpuMesh, Vertex};
use crate::diagnostics::DiagnosticTarget;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{AmbientOcclusionQuality, Antialiasing, Settings};
use crate::shading::gbuffer;
use crate::test_support;
use crate::{Backdrop, Camera, FrameInput, InstanceState, Mobility, Scene, perspective};
use glam::camera;
use glam::{Mat4, UVec2, Vec2, Vec3};
use std::f32::consts::PI;

const SIZE: [u32; 2] = [64, 64];

/// A smooth-shaded UV sphere of radius 1: its normals and UVs vary across
/// every primitive edge.
fn sphere() -> crate::asset::Asset {
    let (rings, segments) = (12, 24);
    let mut vertices = Vec::new();
    for ring in 0..=rings {
        for segment in 0..=segments {
            let (u, v) = (segment as f32 / segments as f32, ring as f32 / rings as f32);
            let (theta, phi) = (u * 2. * PI, v * PI);
            let normal = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            vertices.push(Vertex {
                uv1: [0.0; 2],
                position: normal.to_array(),
                normal: normal.to_array(),
                uv: [u * 4., v * 4.],
                color: [1.; 4],
                tangent: [0.; 4],
            });
        }
    }
    let mut indices = Vec::new();
    for ring in 0..rings {
        for segment in 0..segments {
            let a = ring * (segments + 1) + segment;
            let b = a + segments + 1;
            indices.extend([a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices,
        indices,
        material: 0,
        deformation: Default::default(),
    }];
    // Smooth low roughness: the filtered roughness follows the normal's
    // screen-space derivatives.
    asset.materials[0].roughness = 0.05;
    asset
}

// AR-3: the fused pass writes the same targets as the split G-buffer and
// lighting passes, with ambient occlusion off and on. Plausible defects
// (#353): one form rasterizes another primitive stream, so derivative-filtered
// roughness, normals and texture LOD differ at primitive edges; a form encodes
// a target differently; a form shades with the occlusion, or runs it over
// other inputs (#393). The oracle is the other form's output for the same
// frame.
#[test]
fn fused_and_split_opaque_write_the_same_targets() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, sphere());
    let environment = scene
        .add_environment(
            &device,
            &queue,
            &test_support::environment([40, 60, 90, 255], &[0]),
        )
        .unwrap();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &Settings::default());
    if !renderer.test_fused_supported() {
        let limits = device.limits();
        eprintln!(
            "skipping fused/split comparison: the device has no fused opaque pass \
             ({} colour attachments, {} attachment bytes per sample; it needs 8 and 64)",
            limits.max_color_attachments, limits.max_color_attachment_bytes_per_sample
        );
        return;
    }
    let eye = Vec3::new(0.4, 0.3, 2.6);
    let mut input = FrameInput::new(Camera {
        view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: perspective(1., 1., 0.1),
        eye,
    });
    input.environment = crate::FrameEnvironment::Map(environment);
    input.ambient_occlusion_radius = 0.5;
    // Off after Medium: a frame without ambient occlusion reports none,
    // not the earlier frame's.
    for ambient_occlusion in [
        AmbientOcclusionQuality::Medium,
        AmbientOcclusionQuality::Off,
    ] {
        let settings = Settings {
            ambient_occlusion,
            diagnostics: crate::settings::Diagnostics {
                capture_source_id: true,
                ..Default::default()
            },
            ..Settings::default()
        };
        let mut frame = renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
        let mut targets = |fused| {
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, fused);
            queue.submit([encoder.finish()]);
            let visibility = renderer
                .view
                .diagnostic_target(DiagnosticTarget::AmbientOcclusion)
                .map(|view| test_support::read(&device, &queue, view.texture(), 4));
            assert_eq!(
                visibility.is_some(),
                ambient_occlusion != AmbientOcclusionQuality::Off,
                "ambient occlusion ran unless off"
            );
            let shared = renderer.targets();
            let targets = [
                ("depth", &shared.depth),
                ("normal", &shared.normal),
                ("material", &shared.material),
                ("f0", &shared.f0),
                ("anisotropy", &shared.anisotropy),
                ("motion", &shared.motion),
                ("color", &shared.color),
                ("ambient", &shared.ambient),
                ("source identity", &shared.source_id),
            ]
            .map(|(name, view)| {
                let texture = view.texture();
                let bpp = texture.format().block_copy_size(None).unwrap();
                (name, test_support::read(&device, &queue, texture, bpp))
            });
            (targets, visibility)
        };
        let (fused, fused_visibility) = targets(true);
        let (split, split_visibility) = targets(false);
        for ((name, fused), (_, split)) in fused.iter().zip(&split) {
            assert!(
                fused == split,
                "the fused and split forms wrote different {name} ({ambient_occlusion:?})"
            );
        }
        assert!(
            fused_visibility == split_visibility,
            "the fused and split forms' ambient occlusion differs"
        );
    }
}

/// A square facing +Z at depth `z`, `half` metres from its centre to each
/// side, its U along +X.
fn square(z: f32, half: f32) -> CpuMesh {
    CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| Vertex {
                uv1: [0.0; 2],
                position: [x * half, y * half, z],
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
                tangent: [0.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }
}

// Plausible defects: a masked material's cut-out texels written by the
// G-buffer, lighting or fused pass (no discard there, or one reading another
// texel's alpha), its opaque texels discarded, or the split form's lighting
// pass keeping what its G-buffer pass discarded. The oracle is geometric: a
// square whose base map is cut out over its left half stands in front of an
// opaque floor; the depth behind its cut-out half is the floor's and behind
// its opaque half its own, as the projection places them, and both forms
// write the same targets.
#[test]
fn masked_surfaces_are_cut_out_in_both_opaque_forms() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut floor = test_support::cube();
    floor.meshes = vec![square(-6., 8.)];
    test_support::add_static(&device, &queue, &mut scene, floor);
    let mut masked = test_support::cube();
    masked.meshes = vec![square(-3., 1.)];
    test_support::add_static(
        &device,
        &queue,
        &mut scene,
        test_support::masked(masked, 0.5),
    );
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &Settings::default());
    let projection = perspective(1., 1., 0.1);
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection,
        eye: Vec3::ZERO,
    });
    let settings = Settings {
        ambient_occlusion: AmbientOcclusionQuality::Off,
        diagnostics: crate::settings::Diagnostics {
            capture_source_id: true,
            ..Default::default()
        },
        ..Settings::default()
    };
    let mut frame = renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
    let depth_at = |z: f32| projection.project_point3(Vec3::new(0., 0., z)).z;
    // Behind U = 0.26 (cut out) and U = 0.74 (opaque).
    let expected = [(22, depth_at(-6.)), (41, depth_at(-3.))];
    let forms = if renderer.test_fused_supported() {
        vec![true, false]
    } else {
        vec![false]
    };
    let mut written = Vec::new();
    for fused in forms {
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, fused);
        queue.submit([encoder.finish()]);
        let shared = renderer.targets();
        let depth = test_support::read(&device, &queue, shared.depth.texture(), 4);
        for (x, expected) in expected {
            let at = ((SIZE[1] / 2 * SIZE[0] + x) * 4) as usize;
            let actual = f32::from_le_bytes(depth[at..at + 4].try_into().unwrap());
            assert!(
                (actual - expected).abs() < 1e-6,
                "fused {fused}: depth {actual} at x = {x}, expected {expected}"
            );
        }
        let targets = [
            &shared.depth,
            &shared.normal,
            &shared.material,
            &shared.motion,
            &shared.color,
            &shared.source_id,
        ]
        .map(|view| {
            let texture = view.texture();
            let bpp = texture.format().block_copy_size(None).unwrap();
            test_support::read(&device, &queue, texture, bpp)
        });
        written.push(targets);
    }
    if let [fused, split] = &written[..] {
        assert!(
            fused == split,
            "the fused and split forms cut out differently"
        );
    }
}

// Plausible defects: geometric specular antialiasing filters the base's
// roughness but not the coat's (or the reverse), takes the geometry
// normal's variance from an unnormalized normal, scales the kernel wrongly,
// or measures it in a frame in which the camera's orientation changes it. The oracle is Filament ef1a133's normalFiltering
// (Kaplanyan 2016: kernel min(2 · 0.15 (|∂n/∂x|² + |∂n/∂y|²), 0.2) added
// to α²) applied in f64 to the derivatives of the geometry's own normal: a
// square square to the view at constant depth, whose vertex normals turn
// ±1.3 rad about the view's vertical across it, so the interpolated normal
// before normalizing is linear in each pixel's x and constant in y, and the
// screen derivative a 2×2 quad takes is the normalized normal's difference
// between its two columns' pixel centres. The scene and camera are turned
// together off every axis, which leaves that oracle as it is. The bound,
// 2.5e-3, takes the G-buffer's 8-bit unorm quantization (0.5 / 255) and the
// vertex normals' packing (2.5e-4 seen); either lobe unfiltered, the kernel
// doubled or the normal left unnormalized misses it.
#[test]
fn specular_antialiasing_filters_base_and_coat_by_the_geometry_normals_variance() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const DEPTH: f64 = 2.;
    const TURN: f64 = 1.3;
    const ROUGH: f64 = 0.1;
    const COAT_ROUGH: f64 = 0.2;
    let turn = Mat4::from_rotation_y(0.7) * Mat4::from_rotation_x(0.3) * Mat4::from_rotation_z(0.2);
    let edge_normal = |side: f64| glam::DVec3::new((side * TURN).sin(), 0., (side * TURN).cos());
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y): (f32, f32)| Vertex {
                position: turn
                    .transform_point3(Vec3::new(x, y, -DEPTH as f32))
                    .to_array(),
                normal: turn
                    .transform_vector3(edge_normal(f64::from(x)).as_vec3())
                    .to_array(),
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
                ..bytemuck::Zeroable::zeroed()
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }];
    asset.materials[0].roughness = ROUGH as f32;
    asset.materials[0].clearcoat = 1.;
    asset.materials[0].coat_roughness = COAT_ROUGH as f32;
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, asset);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &Settings::default());
    let fov_y = 1f32;
    let input = FrameInput::new(Camera {
        view: turn.inverse(),
        projection: perspective(fov_y, 1., 0.1),
        eye: Vec3::ZERO,
    });
    let settings = Settings {
        ambient_occlusion: AmbientOcclusionQuality::Off,
        antialiasing: Antialiasing::Off,
        ..Settings::default()
    };
    let mut frame = renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
    let mut encoder = device.create_command_encoder(&Default::default());
    let fused = renderer.test_fused_supported();
    renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, fused);
    queue.submit([encoder.finish()]);
    let material = test_support::read(&device, &queue, renderer.targets().material.texture(), 4);
    // The camera-space x a pixel column's centre sees on the square, and
    // the normalized geometry normal there.
    let half_extent = DEPTH * (f64::from(fov_y) / 2.).tan();
    let x_at =
        |column: u32| ((f64::from(column) + 0.5) / f64::from(SIZE[0]) * 2. - 1.) * half_extent;
    let normal_at = |column: u32| {
        let u = (x_at(column) + 1.) / 2.;
        (edge_normal(-1.) * (1. - u) + edge_normal(1.) * u).normalize()
    };
    let filtered = |rough: f64, kernel: f64| (rough.powi(4) + kernel).clamp(0., 1.).sqrt().sqrt();
    let mut checked = 0;
    let mut worst = 0f64;
    // Quads wholly on the square, its sides at x = ±1.
    for row in SIZE[1] / 2 - 8..SIZE[1] / 2 + 8 {
        for column in 0..SIZE[0] {
            let first = column & !1;
            if x_at(first) - half_extent / f64::from(SIZE[0]) < -1.
                || x_at(first + 1) + half_extent / f64::from(SIZE[0]) > 1.
            {
                continue;
            }
            let du = normal_at(first + 1) - normal_at(first);
            let kernel = (2. * 0.15 * du.length_squared()).min(0.2);
            let at = ((row * SIZE[0] + column) * 4) as usize;
            for (channel, rough) in [(3, COAT_ROUGH), (0, ROUGH)] {
                let observed = f64::from(material[at + channel]) / 255.;
                let expected = filtered(rough, kernel);
                let error = (observed - expected).abs();
                worst = worst.max(error);
                assert!(
                    error < 2.5e-3,
                    "pixel ({column}, {row}) channel {channel}: roughness {observed}, \
                     expected {expected} (kernel {kernel})"
                );
            }
            checked += 1;
        }
    }
    assert!(
        checked >= 16 * 40,
        "only {checked} pixels lie on the square"
    );
    eprintln!("specular antialiasing: {checked} pixels, worst error {worst}");
}

/// An odd size, so the middle pixel looks straight down the camera's axis.
const TURN_SIZE: [u32; 2] = [63, 63];

/// The motion target (x and y per texel) and the number of texels geometry
/// covers after two frames of a static square through `projection`: the
/// camera at the identity pose, then turned by `turn`, facing the square.
fn motion_after_turn(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    projection: Mat4,
    turn: Mat4,
) -> (Vec<Vec2>, usize) {
    let mut scene = Scene::new(device, queue);
    let mut asset = test_support::cube();
    asset.meshes = vec![square(-5., 1.5)];
    let ids = scene.add_asset(device, queue, asset).unwrap();
    scene
        .add_instance(
            device,
            queue,
            InstanceState {
                model: ids.model,
                pose: turn,
                visible: true,
                capture_visible: true,
            },
            Mobility::Static,
        )
        .unwrap();
    // Without antialiasing's jitter, which would move the middle pixel off
    // the axis.
    let settings = Settings {
        antialiasing: Antialiasing::Off,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(device, queue, TURN_SIZE, &settings);
    let output = crate::view::targets::target(device, "turn", TURN_SIZE, gbuffer::COLOR);
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection,
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.2; 3]);
    for view in [Mat4::IDENTITY, turn.inverse()] {
        input.camera.view = view;
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            device,
            queue,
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
    let shared = renderer.targets();
    let motion = test_support::read(device, queue, shared.motion.texture(), 8)
        .chunks_exact(8)
        .map(|texel| {
            Vec2::new(
                test_support::half(&texel[0..2]),
                test_support::half(&texel[2..4]),
            )
        })
        .collect();
    let drawn = test_support::read(device, queue, shared.depth.texture(), 4)
        .chunks_exact(4)
        .filter(|texel| f32::from_le_bytes((*texel).try_into().unwrap()) > 0.)
        .count();
    (motion, drawn)
}

// Plausible defects (#4): a predecessor behind the last camera (clip w <= 0)
// left on screen (the sky's former zero motion, or an epsilon in place of w
// that leaves a point straight behind the camera near the middle), mirrored
// to the other side (an unguarded divide by a negative w), given one
// direction whatever the turn, made infinite or NaN (a divide by zero), or
// kept too close to the screen: the reflections' 3x3 vicinity search moves
// the reprojected position up to three traced texels along each axis
// (world-space reflections trace at half resolution), so a predecessor that
// near the edge takes history back from the screen. The oracle is geometric:
// the camera turns a quarter turn either way or a half turn between two
// frames, more than its field of view, so nothing it sees now was on screen
// before. The square it then faces straddles the last camera's plane after a
// quarter turn, so geometry and sky predecessors lie both beside and behind
// that camera, and the half turn puts the middle pixel's predecessor
// straight behind it. A left turn moves everything right on screen, a right
// turn left.
#[test]
fn a_turn_past_the_view_moves_every_pixel_off_screen_along_the_turn() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = UVec2::from(TURN_SIZE);
    let search = 3. / (size / 2).as_vec2();
    // The sign of every motion's x: right after a left turn, left after a
    // right one.
    for (turn, along) in [(PI / 2., Some(1.)), (-PI / 2., Some(-1.)), (PI, None)] {
        let (motion, drawn) = motion_after_turn(
            &device,
            &queue,
            perspective(1., 1., 0.1),
            Mat4::from_rotation_y(turn),
        );
        let texels = motion.len();
        assert!(
            drawn > 0 && drawn < texels,
            "the turned view shows both the square and the sky ({drawn} of {texels} texels drawn)"
        );
        for (index, &m) in motion.iter().enumerate() {
            let pixel = UVec2::new(index as u32 % size.x, index as u32 / size.x);
            let uv = (pixel.as_vec2() + 0.5) / size.as_vec2();
            let previous = uv - m;
            assert!(
                m.is_finite(),
                "turn {turn}: motion {m} at {pixel} is not finite"
            );
            assert!(
                previous.cmplt(-search).any() || previous.cmpgt(1. + search).any(),
                "turn {turn}: motion {m} at {pixel} puts the previous position {previous} \
                 within the reflections' search of the screen"
            );
            assert!(
                along.is_none_or(|sign| m.x * sign > 0.),
                "turn {turn}: motion {m} at {pixel} is not along the turn"
            );
        }
    }
}

// Plausible defect: the sky's motion divides by a w its direction does not
// have. An orthographic camera gives every direction w = 0, so the sky would
// write infinite or NaN motion to the motion target. The oracle is the
// requirement that motion is finite; the camera turns between the two
// frames and the square keeps geometry in view beside the sky.
#[test]
fn an_orthographic_camera_records_finite_motion() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let projection = camera::rh::proj::directx::orthographic(-3., 3., -3., 3., 10., 0.1);
    let (motion, drawn) =
        motion_after_turn(&device, &queue, projection, Mat4::from_rotation_y(0.2));
    let texels = motion.len();
    assert!(
        drawn > 0 && drawn < texels,
        "the view shows both the square and the sky ({drawn} of {texels} texels drawn)"
    );
    for (index, &m) in motion.iter().enumerate() {
        let pixel = UVec2::new(index as u32 % TURN_SIZE[0], index as u32 / TURN_SIZE[0]);
        assert!(m.is_finite(), "motion {m} at {pixel} is not finite");
    }
}

/// Fresnel's equations: the reflectance of unpolarised light arriving at
/// cosine `cos_i` through a medium of index `n1` onto one of index `n2`, the
/// mean of its s- and p-polarised reflectances.
fn fresnel(n1: f64, n2: f64, cos_i: f64) -> f64 {
    let sin_t = n1 / n2 * (1. - cos_i * cos_i).sqrt();
    let cos_t = (1. - sin_t * sin_t).sqrt();
    let s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let p = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i);
    (s * s + p * p) / 2.
}

// Defects: the G-buffer's F0 ignores a dielectric's IOR (0.04 whatever it
// is), its specular colour or its specular strength, clamps after the
// strength rather than before it, or an edit of them does not reach the
// record the G-buffer pass reads. The oracle is Fresnel's equations at
// normal incidence from air for the IOR, tinted, clamped and scaled as
// KHR_materials_specular defines: min(F0 * colour, 1) * specular.
#[test]
fn gbuffer_f0_is_fresnel_at_the_materials_ior() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    asset.meshes = vec![square(-3., 2.)];
    asset.materials[0].metallic = 0.;
    asset.materials[0].ior = 1.33;
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, asset);
    let material = ids.materials[0];
    let settings = Settings::default();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    let mut check = |scene: &mut Scene, expected: [f64; 3]| {
        let mut frame = renderer.prepare_test_frame(&device, &queue, scene, &input, &settings);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_test_opaque(&device, &queue, &mut encoder, scene, &mut frame, false);
        queue.submit([encoder.finish()]);
        let f0 = test_support::read(&device, &queue, renderer.targets().f0.texture(), 4);
        let at = ((SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) * 4) as usize;
        for (channel, expected) in expected.into_iter().enumerate() {
            let recorded = f64::from(f0[at + channel]);
            assert!(
                (recorded - expected * 255.).abs() <= 0.6,
                "channel {channel}: F0 {recorded}/255, expected {expected}"
            );
        }
    };
    // Water: 0.020, half the default's 0.04.
    check(&mut scene, [fresnel(1., 1.33, 1.); 3]);
    let mut values = scene.material(material).unwrap();
    values.ior = 2.42;
    values.specular_color = [30., 0.5, 0.];
    values.specular = 0.6;
    scene.set_material(&queue, material, values).unwrap();
    let diamond = fresnel(1., 2.42, 1.);
    check(
        &mut scene,
        [30., 0.5, 0.].map(|tint| (diamond * tint).min(1.) * 0.6),
    );
}

// Defects: a lobe still reflects toward a grazing reflectance (F90) of 1
// where F0 is 0: direct light's Schlick Fresnel, the split-sum environment
// response or its multiple scattering, or a rectangle light's Fresnel
// weight. The oracle is KHR_materials_specular: at `specular` 0 a
// dielectric's F0 and F90 are both 0, so it reflects as Lambert alone, and a
// black one reflects nothing. A cube seen with two faces near grazing, lit
// from behind by the sun, a rectangle light and a uniform environment, must
// leave the frame black, opaque (its environment specular from source
// completion) and blended (from lit shading); at `specular` 1 it is lit.
#[test]
fn a_dielectric_without_specular_reflects_as_lambert_alone() {
    use crate::{DirectionalLight, EnvironmentLight, Light, LightShape};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    asset.materials[0].base = [0., 0., 0., 1.];
    asset.materials[0].metallic = 0.;
    asset.materials[0].roughness = 0.3;
    asset.materials[0].specular = 0.;
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, asset);
    let environment = scene
        .add_environment(
            &device,
            &queue,
            &test_support::environment([255; 4], &0x3c00u16.to_le_bytes()),
        )
        .unwrap();
    scene
        .add_light(
            &device,
            &queue,
            Light {
                position: Vec3::new(0., 0.8, -1.5),
                shape: LightShape::Rect {
                    direction: Vec3::new(0., -0.3, 1.),
                    width_axis: Vec3::X,
                    width: 1.5,
                    height: 0.5,
                },
                color: [1.; 3],
                intensity: 20.,
                range: 10.,
                ..Default::default()
            },
        )
        .unwrap();
    let settings = Settings {
        antialiasing: Antialiasing::Off,
        ambient_occlusion: AmbientOcclusionQuality::Off,
        screen_space_reflections: crate::settings::ScreenSpaceReflections::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(&device, "lambert", SIZE, gbuffer::COLOR);
    // The +Y and +X faces lie near grazing from here.
    let eye = Vec3::new(0.25, 0.65, 3.);
    let mut input = FrameInput::new(Camera {
        view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
        projection: perspective(0.8, 1., 0.1),
        eye,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.environment = crate::FrameEnvironment::Map(environment);
    input.reflection_environment = EnvironmentLight {
        yaw: 0.,
        intensity: 1.,
    };
    // From behind the cube, toward the camera, over its top.
    input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(-0.3, -0.4, 1.),
        color: [1.; 3],
        illuminance: 3.,
        shadow: None,
        ..Default::default()
    });
    let mut composite = |scene: &mut Scene| -> Vec<f32> {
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
        test_support::read(&device, &queue, renderer.targets().composite.texture(), 8)
            .chunks_exact(8)
            .flat_map(|texel| (0..3).map(|c| test_support::half(&texel[c * 2..])))
            .collect()
    };
    for alpha in [
        crate::AlphaMode::Opaque,
        crate::AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
    ] {
        let mut values = scene.material(ids.materials[0]).unwrap();
        values.alpha = alpha;
        scene
            .set_material(&queue, ids.materials[0], values)
            .unwrap();
        let none = composite(&mut scene);
        let brightest = none.iter().copied().fold(0., f32::max);
        assert!(
            brightest == 0.,
            "a black dielectric without specular reflected {brightest} ({alpha:?})"
        );
    }
    let mut values = scene.material(ids.materials[0]).unwrap();
    values.specular = 1.;
    scene
        .set_material(&queue, ids.materials[0], values)
        .unwrap();
    let lit = composite(&mut scene);
    assert!(
        lit.iter().filter(|&&value| value > 0.01).count() > 300,
        "the fixture must reflect light at specular 1"
    );
}

// Defects: the G-buffer's grazing reflectance (F90) is derived from F0
// rather than taken from the specular strength (a partial strength reads
// near 1, a low-IOR dielectric below 1), ignores metallic, or mixes the
// wrong way. The oracle is KHR_materials_specular: a dielectric's F90 is its
// specular strength, whatever its IOR, mixed toward 1 by metallic.
#[test]
fn gbuffer_f90_is_the_specular_strength_mixed_toward_one_by_metallic() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    asset.meshes = vec![square(-3., 2.)];
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, asset);
    let material = ids.materials[0];
    let settings = Settings::default();
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    // (IOR, specular, metallic, KHR's F90): partial strengths, a metal, a
    // half metal and ice, whose F0 (0.018) is below water's.
    for (ior, specular, metallic, expected) in [
        (1.5, 0.25, 0., 0.25),
        (1.5, 0.5, 0., 0.5),
        (1.5, 0.25, 1., 1.),
        (1.5, 0.5, 0.5, 0.75),
        (1.31, 1., 0., 1.),
    ] {
        let mut values = scene.material(material).unwrap();
        values.ior = ior;
        values.specular = specular;
        values.metallic = metallic;
        scene.set_material(&queue, material, values).unwrap();
        let mut frame = renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, false);
        queue.submit([encoder.finish()]);
        let recorded =
            test_support::read(&device, &queue, renderer.targets().material.texture(), 2);
        let at = ((SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) * 2) as usize;
        let f90 = f32::from(recorded[at + 1]) / 255.;
        assert!(
            (f90 - expected).abs() < 2.5e-3,
            "IOR {ior}, specular {specular}, metallic {metallic}: F90 {f90}, expected {expected}"
        );
    }
}

/// A device with the renderer's limits but `budget` colour attachment bytes
/// per sample: at 32, the G-buffer pass cannot write the anisotropy target,
/// which a pass of its own then writes.
pub(super) fn device_at_budget(
    adapter: &wgpu::Adapter,
    budget: u32,
) -> (wgpu::Device, wgpu::Queue) {
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: crate::graphics_device::features(adapter),
        required_limits: wgpu::Limits {
            max_color_attachment_bytes_per_sample: budget,
            ..crate::graphics_device::limits(adapter)
        },
        ..Default::default()
    }))
    .unwrap()
}

// Defects: the environment scale, which the anisotropy target records
// beside the anisotropy, is lost on its way to source completion: read from
// another channel (the material target's F90, 1 for a metal), or left
// unwritten by the anisotropy pass of a device that cannot write that
// target with the G-buffer's others. The oracle is
// `SurfaceMaterial::environment_scale`, a multiplier of the environment's
// specular light: a smooth white metal lit by a uniform environment alone
// completes at half scale to half its radiance at scale 1, on the smallest
// attachment budget, whose anisotropy pass writes the scale, and on the
// device's own.
#[test]
fn the_environment_scale_reaches_completion_on_every_attachment_budget() {
    use crate::EnvironmentLight;
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let largest = adapter.limits().max_color_attachment_bytes_per_sample;
    for budget in [32, largest] {
        let (device, queue) = device_at_budget(&adapter, budget);
        let mut scene = Scene::new(&device, &queue);
        let mut asset = test_support::cube();
        asset.materials[0].base = [1.; 4];
        asset.materials[0].metallic = 1.;
        asset.materials[0].roughness = 0.2;
        let (ids, _) = test_support::add_static(&device, &queue, &mut scene, asset);
        let environment = scene
            .add_environment(
                &device,
                &queue,
                &test_support::environment([255; 4], &0x3c00u16.to_le_bytes()),
            )
            .unwrap();
        let settings = Settings {
            antialiasing: Antialiasing::Off,
            ambient_occlusion: AmbientOcclusionQuality::Off,
            screen_space_reflections: crate::settings::ScreenSpaceReflections::Off,
            atmosphere: false,
            ..Settings::default()
        };
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        assert_eq!(
            renderer.test_anisotropy_inline(),
            budget == largest && largest > 32,
            "budget {budget} must take its own G-buffer form"
        );
        let output = crate::view::targets::target(&device, "scale", SIZE, gbuffer::COLOR);
        let eye = Vec3::new(1.6, 1.2, 2.4);
        let mut input = FrameInput::new(Camera {
            view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
            projection: perspective(0.9, 1., 0.1),
            eye,
        });
        input.backdrop = Backdrop::Color([0.; 3]);
        input.environment = crate::FrameEnvironment::Map(environment);
        input.diffuse_environment.intensity = 0.;
        input.reflection_environment = EnvironmentLight {
            yaw: 0.,
            intensity: 1.,
        };
        let mut composite = |scale: f32| -> Vec<f32> {
            let mut values = scene.material(ids.materials[0]).unwrap();
            values.environment_scale = scale;
            scene
                .set_material(&queue, ids.materials[0], values)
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
            test_support::read(&device, &queue, renderer.targets().composite.texture(), 8)
                .chunks_exact(8)
                .flat_map(|texel| (0..3).map(|c| test_support::half(&texel[c * 2..])))
                .collect()
        };
        let whole = composite(1.);
        assert!(
            whole.iter().filter(|&&value| value > 0.05).count() > 300,
            "budget {budget}: the metal must reflect its environment"
        );
        let half = composite(0.5);
        for (channel, (&whole, &half)) in whole.iter().zip(&half).enumerate() {
            assert!(
                (half - whole / 2.).abs() <= whole / 512. + 1e-5,
                "budget {budget}, channel {channel}: {half} at half scale for {whole}"
            );
        }
    }
}

// Defects: the anisotropy target's encoding loses the anisotropy on its way
// to source completion: its strength read from another channel (the
// environment scale's, as the layout before it held the strength), the
// octahedral tangent's channels swapped, or the anisotropy pass of a device
// that cannot write the target with the G-buffer's others writing it
// otherwise. A blended surface takes its environment specular in lit
// shading from the surface it evaluates, never through the G-buffer, so it
// is an independent observation of the same anisotropic lobe: a smooth
// anisotropic white metal sphere, its tangents along its longitude, in an
// environment that varies with direction, completes opaque as it shades
// blended, at the smallest attachment budget and at the device's own.
#[test]
fn an_anisotropic_metal_completes_opaque_as_it_shades_blended() {
    use crate::{AlphaMode, EnvironmentLight};
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    // An environment whose radiance varies along each atlas row, with a
    // period that is not a face's 16 texels.
    let radiance: Vec<u8> = (0..12)
        .flat_map(|texel| {
            let value = 0.5 + 0.4 * (texel as f32 * std::f32::consts::TAU / 12.).sin();
            [value, value * 0.8, value * 0.6, 1.]
                .into_iter()
                .flat_map(|channel| test_support::to_half(channel).to_le_bytes())
        })
        .collect();
    let largest = adapter.limits().max_color_attachment_bytes_per_sample;
    for budget in [32, largest] {
        let (device, queue) = device_at_budget(&adapter, budget);
        let mut asset = sphere();
        for vertex in &mut asset.meshes[0].vertices {
            // The longitude direction, d position / d theta.
            let [x, _, z] = vertex.normal;
            let tangent = Vec3::new(-z, 0., x).try_normalize().unwrap_or(Vec3::X);
            vertex.tangent = [tangent.x, tangent.y, tangent.z, 1.];
        }
        let material = &mut asset.materials[0];
        material.base = [1.; 4];
        material.metallic = 1.;
        material.roughness = 0.3;
        material.anisotropy_strength = 0.4;
        // Single-sided: a blended closed mesh drawn from both sides would
        // show its back faces where they are drawn after its front.
        material.double_sided = false;
        // A mapped normal followed by a normal-changing decal requires
        // resolving the authored anisotropy axis against the final normal.
        // Reprojecting the already-resolved pre-decal axis is different.
        material.normal_texture = Some(crate::asset::MaterialTexture::new(0));
        asset.images = vec![crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([204, 128, 230, 255]),
        ))];
        let mut scene = Scene::new(&device, &queue);
        let (ids, _) = test_support::add_static(&device, &queue, &mut scene, asset);
        let base = scene
            .add_decal_image(crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
                1,
                1,
                image::Rgba([255; 4]),
            )))
            .unwrap();
        let normal = scene
            .add_decal_image(crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
                1,
                1,
                image::Rgba([128, 180, 255, 255]),
            )))
            .unwrap();
        scene
            .add_decal(
                &device,
                &queue,
                crate::Decal {
                    normal: Some(normal),
                    size: Vec3::splat(4.),
                    rotation: glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                    color: [1., 1., 1., 0.7],
                    base_color_mix: 0.,
                    upper_fade: 0.,
                    lower_fade: 0.,
                    ..crate::Decal::new(base)
                },
            )
            .unwrap();
        let environment = scene
            .add_environment(
                &device,
                &queue,
                &test_support::environment([255; 4], &radiance),
            )
            .unwrap();
        let settings = Settings {
            antialiasing: Antialiasing::Off,
            ambient_occlusion: AmbientOcclusionQuality::Off,
            screen_space_reflections: crate::settings::ScreenSpaceReflections::Off,
            atmosphere: false,
            ..Settings::default()
        };
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        assert_eq!(
            renderer.test_anisotropy_inline(),
            budget == largest && largest > 32,
            "budget {budget} must take its own G-buffer form"
        );
        let output = crate::view::targets::target(&device, "anisotropy", SIZE, gbuffer::COLOR);
        let eye = Vec3::new(0.4, 0.3, 2.6);
        let mut input = FrameInput::new(Camera {
            view: camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
            projection: perspective(1., 1., 0.1),
            eye,
        });
        input.backdrop = Backdrop::Color([0.; 3]);
        input.environment = crate::FrameEnvironment::Map(environment);
        input.diffuse_environment.intensity = 0.;
        input.reflection_environment = EnvironmentLight {
            yaw: 0.,
            intensity: 1.,
        };
        let mut composite = |alpha: AlphaMode| -> Vec<f32> {
            let mut values = scene.material(ids.materials[0]).unwrap();
            values.alpha = alpha;
            scene
                .set_material(&queue, ids.materials[0], values)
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
            test_support::read(&device, &queue, renderer.targets().composite.texture(), 8)
                .chunks_exact(8)
                .flat_map(|texel| (0..3).map(|c| test_support::half(&texel[c * 2..])))
                .collect()
        };
        let opaque = composite(AlphaMode::Opaque);
        let blended = composite(AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        });
        assert!(
            blended.iter().filter(|&&value| value > 0.05).count() > 1000,
            "budget {budget}: the sphere must reflect its environment"
        );
        let worst = opaque
            .iter()
            .zip(&blended)
            .map(|(&opaque, &blended)| (opaque - blended).abs() / blended.max(0.05))
            .fold(0., f32::max);
        assert!(
            worst <= 0.02,
            "budget {budget}: opaque and blended differ by {worst} of the blended radiance"
        );
    }
}

// Defects: an orthographic camera's surfaces take the perspective view
// vector toward the eye (#583), in the forward pass's direct light, source
// completion's environment specular or the blended draws' own. The oracle
// is the projection: an orthographic camera's view rays are parallel, so
// two squares of one material facing it under the sun and a uniform
// environment, one before the eye and one between the eye and a near plane
// behind it, shade alike at every pixel, where the eye's direction would
// change across each square and turn away from the one behind the eye.
#[test]
fn an_orthographic_camera_shades_every_surface_along_its_axis() {
    use crate::{DirectionalLight, EnvironmentLight};
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut asset = test_support::cube();
    let shifted = |x: f32, z: f32| {
        let mut mesh = square(z, 1.);
        for vertex in &mut mesh.vertices {
            vertex.position[0] += x;
        }
        mesh
    };
    asset.meshes = vec![shifted(-1., -3.), shifted(1., 3.)];
    asset.materials[0].base = [0.5, 0.5, 0.5, 1.];
    asset.materials[0].metallic = 0.;
    asset.materials[0].roughness = 0.3;
    let (ids, _) = test_support::add_static(&device, &queue, &mut scene, asset);
    let environment = scene
        .add_environment(
            &device,
            &queue,
            &test_support::environment([255; 4], &0x3c00u16.to_le_bytes()),
        )
        .unwrap();
    let settings = Settings {
        antialiasing: Antialiasing::Off,
        ambient_occlusion: AmbientOcclusionQuality::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(&device, "orthographic", SIZE, gbuffer::COLOR);
    // Reversed-Z from 10 m before the eye to 5 m behind it.
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: camera::rh::proj::directx::orthographic(-2., 2., -2., 2., 10., -5.),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.environment = crate::FrameEnvironment::Map(environment);
    input.reflection_environment = EnvironmentLight {
        yaw: 0.,
        intensity: 1.,
    };
    input.directional_lights[0] = Some(DirectionalLight {
        direction: Vec3::new(0.3, 0.2, -1.),
        color: [1.; 3],
        illuminance: 3.,
        shadow: None,
        ..Default::default()
    });
    // Across the square before the eye (x -1.5 and -0.5) and the one behind
    // it (x 0.5 and 1.5), on the middle row.
    let pixels = [8, 24, 40, 56].map(|x| (SIZE[1] / 2 * SIZE[0] + x) as usize);
    for alpha in [
        crate::AlphaMode::Opaque,
        crate::AlphaMode::Blend {
            receives_screen_space_reflections: false,
            keeps_specular: false,
        },
    ] {
        let mut values = scene.material(ids.materials[0]).unwrap();
        values.alpha = alpha;
        scene
            .set_material(&queue, ids.materials[0], values)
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
        let composite =
            test_support::read(&device, &queue, renderer.targets().composite.texture(), 8);
        let shaded = pixels.map(|at| {
            Vec3::from_array([0, 1, 2].map(|c| test_support::half(&composite[at * 8 + c * 2..])))
        });
        assert!(
            shaded[0].min_element() > 0.05,
            "{alpha:?}: the fixture must light the squares, {shaded:?}"
        );
        for (index, &radiance) in shaded.iter().enumerate() {
            assert!(
                (radiance - shaded[0]).abs().max_element() <= 0.01 * shaded[0].max_element(),
                "{alpha:?}: sample {index} shades {radiance}, sample 0 {}",
                shaded[0]
            );
        }
    }
}

// Opaque depth prepass pulls 12-byte positions from group 3 (`caster_positions`)
// for rigid meshes and scatter LOD 0, and falls back to `scene_pulled_position`
// for deforming meshes, shader-displaced meshes, and scatter LOD alternatives.
// Its @invariant clip depth must match `source_vs` bit-for-bit so `Equal` passes
// (fused, lighting, anisotropy fallback) with read-only `depth_ops: None`
// produce byte-identical targets to the split G-buffer + lighting path.
#[test]
fn pulled_depth_prepass_matches_source_vs_across_rigid_deforming_shaded_and_scatter() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    // Exercise both the full fused/split comparison and the 32-byte anisotropy
    // fallback path (read-only depth on GBufferAnisotropy + Lighting).
    let budgets = [adapter.limits().max_color_attachment_bytes_per_sample, 32];
    for budget in budgets {
        let (device, queue) = device_at_budget(&adapter, budget);
        let mut scene = Scene::new(&device, &queue);
        let mut base = test_support::cube();
        base.materials[0].anisotropy_strength = 0.4;
        for v in &mut base.meshes[0].vertices {
            v.tangent = Vec3::from(v.normal)
                .any_orthonormal_vector()
                .extend(1.)
                .to_array();
        }
        // 1. Rigid mesh (pulls 12-byte positions from caster_positions).
        let rigid_model = scene
            .add_asset(&device, &queue, base.clone())
            .unwrap()
            .model;
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::new(-1.4, 0.5, -4.))
                        * Mat4::from_scale(Vec3::splat(0.45)),
                    ..InstanceState::new(rigid_model)
                },
                Mobility::Static,
            )
            .unwrap();
        // 2. Deforming (skinned) mesh (falls back to scene_deformed_position).
        let mut skinned = base.clone();
        for mesh in &mut skinned.meshes {
            mesh.deformation.influences = vec![
                crate::deformation::Influence {
                    joints: [0; 4],
                    weights: [1., 0., 0., 0.],
                };
                mesh.vertices.len()
            ];
        }
        let skinned_model = scene.add_asset(&device, &queue, skinned).unwrap().model;
        let skinned_id = scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::new(1.4, 0.5, -4.))
                        * Mat4::from_scale(Vec3::splat(0.45)),
                    ..InstanceState::new(skinned_model)
                },
                Mobility::Moving,
            )
            .unwrap();
        scene
            .set_instance_deformation(&queue, skinned_id, &[Mat4::from_rotation_y(0.35)], &[])
            .unwrap();
        // 3. Shader-displaced opaque mesh (`depth_has_shader = true`).
        let shader = test_support::add_test_shader(&mut scene);
        let shaded_ids = scene.add_asset(&device, &queue, base.clone()).unwrap();
        test_support::set_shader(&mut scene, &queue, shaded_ids.materials[0], (shader, 0.5));
        test_support::set_test_params(
            &mut scene,
            &queue,
            shaded_ids.materials[0],
            test_support::TestShaderParams {
                direction: [0., 1., 0.],
                amplitude: 0.2,
                frequency: 1.,
                ..Default::default()
            },
        );
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::new(-1.4, -0.7, -4.))
                        * Mat4::from_scale(Vec3::splat(0.45)),
                    ..InstanceState::new(shaded_ids.model)
                },
                Mobility::Static,
            )
            .unwrap();
        // 4. Scatter instances: near placement forces LOD 0 (12-byte
        // caster_positions slab) and far placement forces LOD 1 (NO_POSITIONS
        // scene_source fallback), in disjoint bottom-right sub-regions.
        let scatter_model = scene
            .add_asset(&device, &queue, base.clone())
            .unwrap()
            .model;
        let mut lod_asset = base;
        lod_asset.meshes[0].vertices = lod_asset.meshes[0]
            .vertices
            .iter()
            .map(|v| Vertex {
                position: (Vec3::from(v.position) * 0.9).to_array(),
                ..*v
            })
            .collect();
        let lod_model = scene.add_asset(&device, &queue, lod_asset).unwrap().model;
        let max_error = 0.05;
        scene
            .set_mesh_lods(
                scatter_model,
                0,
                vec![crate::lod::MeshLod {
                    model: lod_model,
                    mesh: 0,
                    max_error,
                }],
            )
            .unwrap();
        let near_pose = Mat4::from_translation(Vec3::new(0.45, -0.7, -2.5))
            * Mat4::from_scale(Vec3::splat(0.45));
        let far_pose = Mat4::from_translation(Vec3::new(10.0, -7.0, -25.0))
            * Mat4::from_scale(Vec3::splat(1.4));
        let projection = perspective(1., 1., 0.1);
        let bounds = [Vec3::splat(-0.5), Vec3::splat(0.5)];
        assert!(
            crate::shading::lod::projected_error(
                [near_pose, Mat4::IDENTITY, projection],
                bounds,
                max_error,
                SIZE
            ) > f64::from(crate::shading::lod::LOD_PIXELS),
            "near scatter placement must select LOD 0 (caster_positions slab)"
        );
        assert!(
            crate::shading::lod::projected_error(
                [far_pose, Mat4::IDENTITY, projection],
                bounds,
                max_error,
                SIZE
            ) <= f64::from(crate::shading::lod::LOD_PIXELS),
            "far scatter placement must select LOD 1 (NO_POSITIONS fallback)"
        );
        let batch = crate::ScatterBatch::new(
            scatter_model,
            &[
                crate::ScatterInstance {
                    pose: near_pose,
                    shader_data: [0.; 4],
                },
                crate::ScatterInstance {
                    pose: far_pose,
                    shader_data: [0.; 4],
                },
            ],
        )
        .unwrap();
        scene.add_scatter(&device, &queue, batch).unwrap();

        let settings = Settings {
            ambient_occlusion: AmbientOcclusionQuality::Off,
            antialiasing: Antialiasing::Off,
            diagnostics: crate::settings::Diagnostics {
                capture_source_id: true,
                ..Default::default()
            },
            ..Settings::default()
        };
        let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
        let mut input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection,
            eye: Vec3::ZERO,
        });
        input.elapsed_seconds = 1.;
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::new(0.2, -0.5, -1.).normalize(),
            color: [1.; 3],
            illuminance: 2.,
            shadow: None,
            ..Default::default()
        });
        let mut frame = renderer.prepare_test_frame(&device, &queue, &mut scene, &input, &settings);
        let fused_fits = renderer.test_fused_fits(renderer.targets().gbuffer());
        let mut run = |fused| {
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode_test_opaque(&device, &queue, &mut encoder, &scene, &mut frame, fused);
            queue.submit([encoder.finish()]);
            let shared = renderer.targets();
            [
                ("depth", &shared.depth),
                ("normal", &shared.normal),
                ("material", &shared.material),
                ("f0", &shared.f0),
                ("anisotropy", &shared.anisotropy),
                ("motion", &shared.motion),
                ("color", &shared.color),
                ("ambient", &shared.ambient),
                ("source identity", &shared.source_id),
            ]
            .map(|(name, view)| {
                let tex = view.texture();
                let bpp = tex.format().block_copy_size(None).unwrap();
                (name, test_support::read(&device, &queue, tex, bpp))
            })
        };
        let split = run(false);
        // Verify all 4 quadrants actually rasterized geometry.
        let depth_bytes = &split[0].1;
        let has_depth_in = |x0: u32, x1: u32, y0: u32, y1: u32, range: std::ops::Range<f32>| {
            (y0..y1).any(|y| {
                (x0..x1).any(|x| {
                    let i = ((y * SIZE[0] + x) * 4) as usize;
                    range.contains(&f32::from_le_bytes(
                        depth_bytes[i..i + 4].try_into().unwrap(),
                    ))
                })
            })
        };
        let has_depth = |x0, x1, y0, y1| has_depth_in(x0, x1, y0, y1, f32::MIN_POSITIVE..1.0);
        assert!(has_depth(0, 32, 0, 32), "budget {budget}: rigid missing");
        assert!(
            has_depth(32, 64, 0, 32),
            "budget {budget}: deforming missing"
        );
        assert!(has_depth(0, 32, 32, 64), "budget {budget}: shaded missing");
        assert!(
            has_depth_in(32, 50, 32, 64, 0.02..1.0),
            "budget {budget}: near scatter (LOD 0) missing"
        );
        assert!(
            has_depth_in(52, 64, 32, 64, 0.001..0.01),
            "budget {budget}: far scatter (LOD 1) missing"
        );
        // Correctness oracle: bit-exact parity between fused depth prepass and
        // split G-buffer across rigid, deforming, shaded, and scatter LOD 0/1.
        if fused_fits {
            let fused = run(true);
            for ((name, fused), (_, split)) in fused.iter().zip(&split) {
                assert!(
                    fused == split,
                    "budget {budget}: fused depth prepass and split differed on {name}"
                );
            }
        }
    }
}

// Plausible defects: two-pass opaque still runs `light culling before geometry`
// when all decals are outside the view frustum; or skipping it leaks frame 1's
// stale decal tile counts onto frame 2's G-buffer; or skips opaque light
// culling and drops the point light.
#[test]
fn two_pass_skips_sky_cull_when_decals_out_of_frustum_without_leaking_stale_decals() {
    let Some((device, queue)) = test_support::device_choosing(|adapter| {
        crate::graphics_device::features(adapter)
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY)
    }) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut wall = test_support::cube();
    wall.meshes = vec![square(-2., 3.)];
    wall.materials[0].base = [0.9, 0.9, 0.9, 1.];
    wall.materials[0].roughness = 0.8;
    test_support::add_static(&device, &queue, &mut scene, wall);

    // A bright red decal image and a white point light in view.
    let red_image = scene
        .add_decal_image(crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
            2,
            2,
            image::Rgba([255, 0, 0, 255]),
        )))
        .unwrap();
    let in_view = crate::Decal {
        position: Vec3::new(0., 0., -2.),
        rotation: glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        size: Vec3::new(4., 1., 4.),
        base_color: red_image,
        normal: None,
        metallic_roughness: None,
        color: [1.; 4],
        base_color_mix: 1.,
        upper_fade: 0.,
        lower_fade: 0.,
        normal_fade: 0.,
    };
    let decal_id = scene.add_decal(&device, &queue, in_view).unwrap();
    scene
        .add_light(
            &device,
            &queue,
            crate::Light {
                position: Vec3::new(0., 0., -0.5),
                shape: crate::LightShape::Point {
                    radius: crate::LightShape::DEFAULT_RADIUS,
                },
                color: [1.; 3],
                intensity: 15.,
                range: 10.,
                ..Default::default()
            },
        )
        .unwrap();

    let mut settings = Settings {
        ambient_occlusion: AmbientOcclusionQuality::Off,
        antialiasing: Antialiasing::Off,
        ..Settings::default()
    };
    settings.diagnostics.disable.fused_opaque = true;

    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let mut timing = crate::timing::GpuTiming::new(&device, &queue);
    let output = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("two-pass decal test output"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output.create_view(&Default::default());
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    let center = (SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize;

    let mut render_frame = |scene: &mut Scene| {
        if let Some(t) = timing.as_mut() {
            let _ = t.begin_frame(&device, &queue);
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &input,
            &settings,
            &output_view,
            timing.as_ref(),
        );
        queue.submit([encoder.finish()]);
        if let Some(t) = timing.as_mut() {
            t.submitted(&queue);
        }
        renderer.finish_frame(scene);
        let has_decals = renderer.view.views.clusters.has_decals();
        let color = test_support::read_view(&device, &queue, &renderer.targets().color, SIZE);
        let normal = test_support::read_view(&device, &queue, &renderer.targets().normal, SIZE);
        let material = test_support::read_view(&device, &queue, &renderer.targets().material, SIZE);
        let passes = timing.as_mut().map(|t| {
            for _ in 0..8 {
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                if let Some(frame) = t.begin_frame(&device, &queue).next_back() {
                    return frame.passes;
                }
            }
            panic!("frame timings did not complete");
        });
        (has_decals, color, normal, material, passes)
    };

    // Frame 1: decal in view -> preliminary sky-depth cull runs and red decal applies.
    let (f1_decals, f1_color, _, _, f1_passes) = render_frame(&mut scene);
    assert!(f1_decals, "frame 1 decal is in frustum");
    if let Some(passes) = f1_passes {
        assert!(
            passes
                .iter()
                .any(|p| p.name == "light culling before geometry"),
            "frame 1 must run preliminary sky-depth light cull: {passes:?}"
        );
    }
    let c1 = f1_color[center];
    assert!(
        c1[0] > 0.1 && c1[0] > c1[1] * 2.0,
        "frame 1 wall should be tinted red by decal: {c1:?}"
    );

    // Frame 2: move decal far behind camera while point light stays in view.
    let out_of_view = crate::Decal {
        position: Vec3::new(0., 0., 50.),
        ..in_view
    };
    scene.set_decal(&queue, decal_id, out_of_view).unwrap();
    let (f2_decals, f2_color, f2_normal, f2_material, f2_passes) = render_frame(&mut scene);
    assert!(!f2_decals, "frame 2 decal is outside frustum");
    if let Some(passes) = f2_passes {
        assert!(
            !passes
                .iter()
                .any(|p| p.name == "light culling before geometry"),
            "frame 2 must skip preliminary sky-depth light cull: {passes:?}"
        );
        assert!(
            passes.iter().any(|p| p.name == "light culling"),
            "frame 2 must still run opaque light culling for the point light: {passes:?}"
        );
    }
    let c2 = f2_color[center];
    assert!(
        c2[0] > 0.1 && (c2[0] - c2[1]).abs() < 1e-3 && (c2[1] - c2[2]).abs() < 1e-3,
        "frame 2 wall must be neutral white lit by point light with zero stale red decal: {c2:?}"
    );

    // Frame 3: remove decal completely -> Frame 2 must match Frame 3 identically.
    scene.remove_decal(decal_id).unwrap();
    let (f3_decals, f3_color, f3_normal, f3_material, _) = render_frame(&mut scene);
    assert!(!f3_decals);
    assert_eq!(
        f2_color, f3_color,
        "frame 2 color must match decal-free frame 3"
    );
    assert_eq!(
        f2_normal, f3_normal,
        "frame 2 normal must match decal-free frame 3"
    );
    assert_eq!(
        f2_material, f3_material,
        "frame 2 material must match decal-free frame 3"
    );
}
