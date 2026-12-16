//! Deformation on a real GPU: the deform stage's vertices against the CPU
//! morph and skin blends that define them (glTF 2.0's skinning and morph
//! target equations), and what a deforming instance draws: its motion, its
//! culling and its shadow.
use super::DeformedMesh;
use crate::asset::{Asset, CpuMesh, Vertex};
use crate::content::identity::Identity;
use crate::deformation::{Influence, MeshDeformation, MorphDelta, MorphTarget};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::stages::deform::Deform;
use crate::test_support;
use crate::{Camera, FrameInput, InstanceId, InstanceState, Mobility, ModelId, Scene, SceneError};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

/// A quad facing +Z at depth `z` around (`x`, 0), `half` metres to each
/// side, with varied normals and tangents of both handedness.
fn quad(x: f32, z: f32, half: f32, deformation: MeshDeformation) -> CpuMesh {
    let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)];
    CpuMesh {
        vertices: corners
            .iter()
            .enumerate()
            .map(|(i, &(u, v))| Vertex {
                uv1: [0.0; 2],
                position: [x + u * half, v * half, z],
                normal: Vec3::new(0.3 * u, 0.2 * v, 1.).normalize().to_array(),
                uv: [(u + 1.) / 2., (1. - v) / 2.],
                color: [1.; 4],
                // Unit and perpendicular to the normal, as glTF requires.
                tangent: Vec3::new(1., 0., -0.3 * u)
                    .normalize()
                    .extend(if i == 2 { -1. } else { 1. })
                    .to_array(),
            })
            .collect(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation,
    }
}

/// An asset of `meshes` with the fixture material.
fn asset(meshes: Vec<CpuMesh>) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes = meshes;
    asset
}

fn moving(
    scene: &mut Scene,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    model: ModelId,
) -> InstanceId {
    let state = InstanceState {
        model,
        pose: Mat4::IDENTITY,
        visible: true,
        capture_visible: true,
    };
    scene
        .add_instance(device, queue, state, Mobility::Moving)
        .unwrap()
}

/// Each vertex of `instance` as the deform stage writes it for the next
/// frame: position, normal and tangent, in its model's vertex order.
fn deformed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    instance: InstanceId,
    vertices: u32,
) -> Vec<(Vec3, Vec3, Vec4)> {
    scene.begin_frame(device, queue);
    let mut encoder = device.create_command_encoder(&Default::default());
    Deform::new(device).dispatch(
        (device, &crate::view::compile::Compiler::new(device)),
        queue,
        &mut encoder,
        scene,
        None,
    );
    queue.submit([encoder.finish()]);
    let words = crate::test_support::read_words(device, queue, scene.rays.source());
    let f = |at: u32| f32::from_bits(words[at as usize]);
    let v3 = |at: u32| Vec3::new(f(at), f(at + 1), f(at + 2));
    let [positions, _, normals] = scene
        .instances
        .slots
        .at(instance.index())
        .unwrap()
        .deformation
        .as_ref()
        .unwrap()
        .record;
    (0..vertices)
        .map(|v| {
            let frame = normals + v * 7;
            (
                v3(positions + v * 3),
                v3(frame),
                v3(frame + 3).extend(f(frame + 6)),
            )
        })
        .collect()
}

fn close(a: Vec4, b: Vec4) -> bool {
    (a - b).abs().max_element() <= 2e-5 * b.abs().max_element().max(1.)
}

/// A skinned and morphed mesh, then a morphed mesh after its vertices, with
/// out-of-order weight indices and unnormalized weights, and joints with
/// nonuniform scale (and one more than the influences name).
fn fixture() -> (Vec<CpuMesh>, [Mat4; 5]) {
    let displacement = |seed: f32| {
        (0..4)
            .map(|v| {
                let s = seed + v as f32;
                MorphDelta {
                    position: [0.1 * s, -0.05 * s, 0.02 * s * s],
                    normal: [0.03 * s, 0.01, -0.02 * s],
                    tangent: [0., 0.04 * s, 0.01],
                }
            })
            .collect::<Vec<_>>()
    };
    let targets = vec![
        MorphTarget {
            weight: 1,
            deltas: displacement(1.),
        },
        MorphTarget {
            weight: 0,
            deltas: displacement(-2.),
        },
    ];
    let influences = vec![
        Influence {
            joints: [0, 0, 0, 0],
            weights: [1., 0., 0., 0.],
        },
        Influence {
            joints: [0, 1, 0, 0],
            weights: [0.25, 0.75, 0., 0.],
        },
        // Unnormalized: the scene normalizes.
        Influence {
            joints: [1, 2, 3, 0],
            weights: [2., 1., 1., 0.],
        },
        Influence {
            joints: [3, 2, 1, 0],
            weights: [0.1, 0.2, 0.3, 0.4],
        },
    ];
    let skinned = MeshDeformation {
        influences,
        morph_targets: targets.clone(),
    };
    let morphed = MeshDeformation {
        influences: Vec::new(),
        morph_targets: targets,
    };
    let joints = [
        Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_y(0.3),
            Vec3::new(0.5, 0., 0.),
        ),
        Mat4::from_scale_rotation_translation(
            Vec3::new(2., 0.5, 1.),
            Quat::from_rotation_x(0.7),
            Vec3::new(0., 1., -1.),
        ),
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.5),
            Quat::from_rotation_z(-0.4),
            Vec3::Z * 0.3,
        ),
        Mat4::from_translation(Vec3::Y * -0.2),
        // Beyond those the influences name: ignored.
        Mat4::ZERO,
    ];
    (
        vec![quad(0., -2., 0.5, skinned), quad(1., -3., 0.25, morphed)],
        joints,
    )
}

/// `mesh`'s vertices under `joints` and `weights` by glTF 2.0's definition:
/// each displaced by its targets at their weights, its normal then unit
/// (its rest normal where the targets cancel it, which leaves no
/// direction), then transformed by the
/// weighted sum of its joint matrices (normals by its inverse transpose,
/// whose direction the deform stage's cofactor shares while the sum does
/// not mirror, as no fixture's does);
/// and for each, a bound on how much that transform can magnify an error in
/// its rest normal or tangent (the Frobenius condition number of its linear
/// part, 1 unskinned).
fn cpu_blend(mesh: &CpuMesh, joints: &[Mat4], weights: &[f32]) -> Vec<((Vec3, Vec3, Vec4), f32)> {
    let deformation = &mesh.deformation;
    mesh.vertices
        .iter()
        .enumerate()
        .map(|(v, vertex)| {
            let mut position = Vec3::from_array(vertex.position);
            let rest_normal = Vec3::from_array(vertex.normal);
            let mut normal = rest_normal;
            let tangent = Vec4::from_array(vertex.tangent);
            let mut direction = tangent.truncate();
            for target in &deformation.morph_targets {
                let weight = weights[target.weight as usize];
                let delta = target.deltas[v];
                position += weight * Vec3::from_array(delta.position);
                normal += weight * Vec3::from_array(delta.normal);
                direction += weight * Vec3::from_array(delta.tangent);
            }
            let normal = normal.try_normalize().unwrap_or(rest_normal);
            let Some(influence) = deformation.influences.get(v) else {
                return ((position, normal, direction.extend(tangent.w)), 1.);
            };
            let sum: f32 = influence.weights.iter().sum();
            let matrix = influence
                .joints
                .iter()
                .zip(influence.weights)
                .fold(Mat4::ZERO, |m, (&joint, weight)| {
                    m + joints[joint as usize] * (weight / sum)
                });
            let linear = Mat3::from_mat4(matrix);
            let frobenius = |m: Mat3| {
                (m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared())
                    .sqrt()
            };
            (
                (
                    matrix.transform_point3(position),
                    (linear.inverse().transpose() * normal).normalize(),
                    (linear * direction).normalize().extend(tangent.w),
                ),
                frobenius(linear) * frobenius(linear.inverse()),
            )
        })
        .collect()
}

// Plausible defects: the deform stage reads a joint, weight, influence or
// morph displacement from the wrong word (another vertex's, another mesh's,
// the wrong target's weight), multiplies matrices in the wrong order or
// layout, skips weight normalization, skins before morphing, transforms
// normals by the matrix instead of its inverse transpose, or writes one
// mesh's vertices over another's. The oracle is glTF 2.0's definition
// evaluated on the CPU from the same inputs (`cpu_blend`). The deform stage
// reads its rest normal and tangent packed, each within 0.01° (the Vertex
// encoding), so they are held to that error as the blend can magnify it;
// positions stay exact.
#[test]
fn deformed_vertices_match_the_cpu_morph_and_skin_blends() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (meshes, joints) = fixture();
    for ray_data in [crate::RayData::Enabled, crate::RayData::Disabled] {
        let mut scene = Scene::with_options(&device, &queue, crate::SceneOptions { ray_data });
        let model = scene
            .add_asset(&device, &queue, asset(meshes.clone()))
            .unwrap()
            .model;
        let instance = moving(&mut scene, &device, &queue, model);
        let weights = [0.5, -0.25];
        scene
            .set_instance_deformation(&queue, instance, &joints, &weights)
            .unwrap();
        let observed = deformed(&device, &queue, &mut scene, instance, 8);
        for (mesh_index, mesh) in meshes.iter().enumerate() {
            for (v, (expected, condition)) in
                cpu_blend(mesh, &joints, &weights).into_iter().enumerate()
            {
                let (p, n, t) = observed[mesh_index * 4 + v];
                let packed = |a: Vec4, b: Vec4| {
                    (a - b).abs().max_element()
                        <= 0.01f32.to_radians() * condition * b.abs().max_element().max(1.)
                };
                assert!(
                    close(p.extend(0.), expected.0.extend(0.))
                        && packed(n.extend(0.), expected.1.extend(0.))
                        && packed(t, expected.2),
                    "mesh {mesh_index} vertex {v}: deformed {:?}, expected {expected:?}",
                    (p, n, t)
                );
            }
        }
        // Fewer joints or weights than the model takes are refused, and change
        // nothing.
        for (joints, weights) in [(&joints[..3], &weights[..]), (&joints[..], &weights[..1])] {
            assert!(matches!(
                scene.set_instance_deformation(&queue, instance, joints, weights),
                Err(SceneError::DeformationMismatch)
            ));
        }
        assert_eq!(deformed(&device, &queue, &mut scene, instance, 8), observed);
    }
}

// Plausible defects: the skinned bounds leave out a joint's vertices, use a
// joint's matrix for another joint's box, or grow by morph displacements
// without the sign of a negative weight, so culling drops a visible
// deformed mesh. The oracle is the CPU blend (`cpu_blend`): every deformed
// vertex lies within its mesh's bounds.
#[test]
fn skinned_and_morphed_bounds_hold_every_deformed_vertex() {
    let (meshes, joints) = fixture();
    let swung =
        joints.map(|joint| Mat4::from_rotation_z(1.2) * joint * Mat4::from_rotation_x(-0.9));
    for joints in [joints, swung] {
        for weights in [[0.5, -0.25], [-1.5, 2.], [0., 0.]] {
            for mesh in &meshes {
                let [low, high] =
                    DeformedMesh::new(&mesh.vertices, &mesh.deformation).bounds(&joints, &weights);
                let slack = 1e-5 * low.abs().max(high.abs()).max_element().max(1.);
                for ((position, _, _), _) in cpu_blend(mesh, &joints, &weights) {
                    assert!(
                        position.cmpge(low - slack).all() && position.cmple(high + slack).all(),
                        "{position} outside {low}..{high} at weights {weights:?}"
                    );
                }
            }
        }
    }
}

// Plausible defects: a deforming instance is accepted as static, swaps its
// model, or takes part in levels of detail, whose cached or alternative
// geometry would not show its deformation.
#[test]
fn deforming_models_take_only_moving_instances_that_keep_their_model() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let skin = MeshDeformation {
        influences: vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.],
            };
            4
        ],
        morph_targets: Vec::new(),
    };
    let deforming = scene
        .add_asset(&device, &queue, asset(vec![quad(0., -2., 1., skin)]))
        .unwrap()
        .model;
    let rigid = scene
        .add_asset(
            &device,
            &queue,
            asset(vec![quad(0., -2., 1., MeshDeformation::default())]),
        )
        .unwrap()
        .model;
    let state = |model| InstanceState {
        model,
        pose: Mat4::IDENTITY,
        visible: true,
        capture_visible: true,
    };
    assert!(matches!(
        scene.add_instance(&device, &queue, state(deforming), Mobility::Static),
        Err(SceneError::DeformingModel)
    ));
    let instance = moving(&mut scene, &device, &queue, deforming);
    let other = moving(&mut scene, &device, &queue, rigid);
    for (id, model) in [(instance, rigid), (other, deforming)] {
        assert!(matches!(
            scene.set_instance(&queue, id, state(model)),
            Err(SceneError::DeformingModel)
        ));
    }
    assert!(matches!(
        scene.set_instance_deformation(&queue, other, &[Mat4::IDENTITY], &[]),
        Err(SceneError::DeformationMismatch)
    ));
    let lod = crate::lod::MeshLod {
        model: rigid,
        mesh: 0,
        max_error: 0.1,
    };
    assert!(matches!(
        scene.set_mesh_lods(deforming, 0, vec![lod]),
        Err(SceneError::DeformingModel)
    ));
}

const SIZE: [u32; 2] = [32, 32];

/// A renderer without antialiasing's jitter or post effects, and a camera
/// at the origin looking down -Z.
fn camera_frames(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (TestRenderer, Settings, FrameInput) {
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let renderer = TestRenderer::for_test(device, queue, SIZE, &settings);
    let input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    (renderer, settings, input)
}

// Plausible defects: the camera passes draw the model's bind pose, or the
// deformed position for the previous one, so a moving joint writes no or
// the wrong motion; a frame after it, posed the same or not posed at all,
// keeps a stale slot, so a joint that stopped still writes motion or the
// plane is drawn elsewhere; or culling tests the bind pose's bounds, which
// here lie outside the view, and draws nothing. The oracle is the
// joint's displacement projected by the camera: a plane facing the camera
// translated within it moves every covered pixel by the same screen offset.
#[test]
fn a_moving_joint_writes_its_screen_displacement_as_motion() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let (mut renderer, settings, input) = camera_frames(&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    // Bound to one joint, at bind ten metres to the right, out of view.
    let skin = MeshDeformation {
        influences: vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.],
            };
            4
        ],
        morph_targets: Vec::new(),
    };
    let model = scene
        .add_asset(&device, &queue, asset(vec![quad(10., -4., 1., skin)]))
        .unwrap()
        .model;
    let instance = moving(&mut scene, &device, &queue, model);
    let output = crate::view::targets::target(&device, "skinned frames", SIZE, gbuffer::COLOR);
    let step = Vec3::new(0.2, 0.1, 0.);
    let joint = |at: Vec3| Mat4::from_translation(Vec3::X * -10. + at);
    // The motion and depth at the centre of a frame that poses the joint at
    // `at`, or leaves it as the last frame posed it.
    let mut frame = |scene: &mut Scene, at: Option<Vec3>| {
        if let Some(at) = at {
            scene
                .set_instance_deformation(&queue, instance, &[joint(at)], &[])
                .unwrap();
        }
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
        let targets = renderer.targets();
        let motion = test_support::read(&device, &queue, targets.motion.texture(), 8);
        let depth = test_support::read(&device, &queue, targets.depth.texture(), 4);
        let texel = ((SIZE[1] / 2) * SIZE[0] + SIZE[0] / 2) as usize * 4;
        (
            [
                test_support::half(&motion[texel * 2..texel * 2 + 2]),
                test_support::half(&motion[texel * 2 + 2..texel * 2 + 4]),
            ],
            f32::from_le_bytes(depth[texel..texel + 4].try_into().unwrap()),
        )
    };
    frame(&mut scene, Some(Vec3::ZERO));
    let (observed, posed_depth) = frame(&mut scene, Some(step));
    let uv = |p: Vec3| {
        let clip = input.camera.projection * input.camera.view * p.extend(1.);
        [clip.x / clip.w * 0.5 + 0.5, clip.y / clip.w * -0.5 + 0.5]
    };
    let (now, then) = (
        uv(Vec3::new(0., 0., -4.)),
        uv(Vec3::new(0., 0., -4.) - step),
    );
    let expected = [now[0] - then[0], now[1] - then[1]];
    for axis in 0..2 {
        assert!(
            (observed[axis] - expected[axis]).abs() <= 2e-3 * expected[axis].abs().max(0.01),
            "motion {observed:?}, expected {expected:?}"
        );
    }
    assert!(posed_depth > 0., "the posed plane was not drawn");
    // Not posed at all, while the other slot holds the earlier pose, then
    // posed again where it was: no motion, and the plane is still drawn
    // where it was posed, not at its bind pose.
    for at in [None, Some(step)] {
        assert_eq!(
            frame(&mut scene, at),
            ([0.; 2], posed_depth),
            "a joint that stayed ({at:?}) wrote motion or moved"
        );
    }
}

// Plausible defects: shadow casters draw the model's bind-pose positions, or
// read the deformed positions at the wrong offset of the scene source. The
// oracle is the depth an orthographic cascade stores for the deformed plane.
#[test]
fn deformed_casters_cast_at_their_deformed_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const DEPTH: u32 = 16;
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("deformed caster depth"),
        size: wgpu::Extent3d {
            width: DEPTH,
            height: DEPTH,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_view = depth.create_view(&Default::default());
    let mut renderer = TestRenderer::for_test(&device, &queue, [DEPTH; 2], &Settings::default());
    let mut frame = FrameInput::new(Camera {
        view: Mat4::from_translation(Vec3::X * 100.),
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    frame.directional_lights[0] = Some(crate::DirectionalLight {
        direction: Vec3::NEG_Z,
        color: [1.; 3],
        illuminance: 1.,
        shadow: None,
        ..Default::default()
    });
    for ray_data in [crate::RayData::Enabled, crate::RayData::Disabled] {
        let mut scene = Scene::with_options(&device, &queue, crate::SceneOptions { ray_data });
        // A rigid mesh before the deforming one, so its positions start past
        // the model's first vertex.
        let skin = MeshDeformation {
            influences: vec![
                Influence {
                    joints: [0; 4],
                    weights: [1., 0., 0., 0.],
                };
                4
            ],
            morph_targets: Vec::new(),
        };
        let meshes = vec![
            quad(5., 0.9, 0.1, MeshDeformation::default()),
            quad(0., 0.9, 2., skin),
        ];
        let model = scene
            .add_asset(&device, &queue, asset(meshes))
            .unwrap()
            .model;
        let instance = moving(&mut scene, &device, &queue, model);
        // Bind depth 0.9 in the cascade's clip space; posed to 0.4.
        scene
            .set_instance_deformation(
                &queue,
                instance,
                &[Mat4::from_translation(Vec3::Z * -0.5)],
                &[],
            )
            .unwrap();
        let prepared =
            renderer.prepare_test_frame(&device, &queue, &mut scene, &frame, &Settings::default());
        renderer.set_test_cascade((&device, &queue), &scene, &prepared, Mat4::IDENTITY);
        let mut encoder = device.create_command_encoder(&Default::default());
        Deform::new(&device).dispatch(
            (&device, &crate::view::compile::Compiler::new(&device)),
            &queue,
            &mut encoder,
            &scene,
            None,
        );
        renderer.encode_test_shadows(
            &device,
            &queue,
            &mut encoder,
            &scene,
            &prepared,
            Some(&depth_view),
        );
        queue.submit([encoder.finish()]);
        let bytes = test_support::read(&device, &queue, &depth, 4);
        let observed: &[f32] = bytemuck::cast_slice(&bytes);
        for (i, &depth) in observed.iter().enumerate() {
            assert!(
                (depth - 0.4).abs() < 1e-6,
                "texel {i}: depth {depth}, expected the deformed plane's 0.4"
            );
        }
    }
}

// Plausible defect: a skinned tangent that the skin collapses normalised as
// is, so the deformed tangent stores NaN, which no later zero test catches
// and anisotropic shading spreads. A joint scaled to zero collapses it, as
// a rig hides a part. The oracle is glTF 2.0's skinning: the tangent times
// the joint's linear part, here zero, with the vertex's handedness kept
// (the Vertex encoding's ±1), and every position at the joint's
// translation.
#[test]
fn a_collapsed_skinned_tangent_stays_zero_with_its_handedness() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let skin = MeshDeformation {
        influences: vec![
            Influence {
                joints: [0, 0, 0, 0],
                weights: [1., 0., 0., 0.],
            };
            4
        ],
        morph_targets: Vec::new(),
    };
    let mesh = quad(0., -2., 0.5, skin);
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, asset(vec![mesh.clone()]))
        .unwrap()
        .model;
    let instance = moving(&mut scene, &device, &queue, model);
    let translation = Vec3::new(0.3, 0.2, -1.);
    let joint = Mat4::from_scale_rotation_translation(Vec3::ZERO, Quat::IDENTITY, translation);
    scene
        .set_instance_deformation(&queue, instance, &[joint], &[])
        .unwrap();
    let observed = deformed(&device, &queue, &mut scene, instance, 4);
    for (v, (vertex, (p, _, t))) in mesh.vertices.iter().zip(observed).enumerate() {
        assert!(
            p == translation && t == Vec4::new(0., 0., 0., vertex.tangent[3]),
            "vertex {v}: position {p}, tangent {t}"
        );
    }
}

// Plausible defects: a skinned normal taken through the skin's inverse,
// which divides by its zero determinant when a joint is scaled to zero on
// an axis, so the deformed normal stores NaN that shading and TAA spread;
// one taken through the skin itself, which tilts it off the flattened
// surface; or one flipped by the sign of the skin's determinant, which is
// rounding noise once a glTF joint's inverse bind rotates the zeroed axis,
// and which turns a mirrored skin's normal against its deformed winding.
// The oracle is the geometry read back: a quad facing +Z flattened by a
// joint scaled (1, 1, 0) is a plane, and every vertex normal, whatever its
// rest lean, is that plane's normal on the side its deformed winding faces;
// a mirrored joint keeps the normals' lean of at most 20° off the face, so
// each lies within it of the side its deformed winding faces. A joint
// scaled (1, 0, 0) collapses the quad to a line, which has no normal, and
// each vertex keeps its rest normal (within the Vertex encoding's 0.01°).
#[test]
fn a_joint_scaled_to_zero_on_an_axis_gives_the_flattened_surface_normal() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let skin = MeshDeformation {
        influences: vec![
            Influence {
                joints: [0, 0, 0, 0],
                weights: [1., 0., 0., 0.],
            };
            4
        ],
        morph_targets: Vec::new(),
    };
    let mesh = quad(0., -2., 0.5, skin);
    let rotation = Quat::from_rotation_x(0.4) * Quat::from_rotation_y(-0.3);
    let bind = Mat4::from_quat(Quat::from_rotation_x(0.5) * Quat::from_rotation_z(0.2));
    let flattened = Vec3::new(1., 1., 0.);
    for (scale, inverse_bind) in [
        (flattened, Mat4::IDENTITY),
        (flattened, bind),
        (Vec3::new(1., 1., -1.), bind),
        (Vec3::new(1., 0., 0.), Mat4::IDENTITY),
    ] {
        let mut scene = Scene::new(&device, &queue);
        let model = scene
            .add_asset(&device, &queue, asset(vec![mesh.clone()]))
            .unwrap()
            .model;
        let instance = moving(&mut scene, &device, &queue, model);
        let joint =
            Mat4::from_scale_rotation_translation(scale, rotation, Vec3::new(0.3, 0.2, -1.))
                * inverse_bind;
        scene
            .set_instance_deformation(&queue, instance, &[joint], &[])
            .unwrap();
        let observed = deformed(&device, &queue, &mut scene, instance, 4);
        // The quad's corners wind counter-clockwise about its rest +Z.
        let (p0, p1, p3) = (observed[0].0, observed[1].0, observed[3].0);
        let winding = (p1 - p0).cross(p3 - p0).normalize();
        for (v, (vertex, (_, n, _))) in mesh.vertices.iter().zip(observed).enumerate() {
            let held = if scale.y == 0. {
                (n - Vec3::from_array(vertex.normal)).length() <= 3e-4
            } else if scale == flattened {
                (n - winding).length() <= 3e-4
            } else {
                n.dot(winding) >= 20f32.to_radians().cos() - 1e-3
            };
            assert!(
                n.is_finite() && held,
                "scale {scale}, inverse bind {inverse_bind}, vertex {v}: normal {n}, winding {winding}"
            );
        }
    }
}

// Plausible defects: morphed normals stored as summed, so morph targets that
// cancel a normal store zero, which every pass then normalises to NaN
// (object_normal), and the skin keeps zero for a skinned one; or the
// fallback taken from the summed vector rather than the rest normal. The
// oracle is glTF 2.0's definition (`cpu_blend`) on normal deltas that sum
// with the rest normal to exactly zero in f32: 2^30 absorbs every rest
// component (each below half its ulp of 128), and -2^30 then leaves zero.
// A vertex whose morphs cancel its normal has no morphed direction, so it
// keeps its rest normal unskinned, and skinned that normal through the
// joint (within the Vertex encoding's 0.01°).
#[test]
fn morphs_that_cancel_a_normal_keep_the_rest_normal() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let cancelling = |weight: u32, normal: f32| MorphTarget {
        weight,
        deltas: vec![
            MorphDelta {
                position: [0.; 3],
                normal: [normal; 3],
                tangent: [0.; 3],
            };
            4
        ],
    };
    let big = 2f32.powi(30);
    let morphs = vec![cancelling(0, big), cancelling(1, -big)];
    let skin = vec![
        Influence {
            joints: [0, 0, 0, 0],
            weights: [1., 0., 0., 0.],
        };
        4
    ];
    let meshes = vec![
        quad(
            0.,
            -2.,
            0.5,
            MeshDeformation {
                influences: Vec::new(),
                morph_targets: morphs.clone(),
            },
        ),
        quad(
            1.,
            -3.,
            0.25,
            MeshDeformation {
                influences: skin,
                morph_targets: morphs,
            },
        ),
    ];
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, asset(meshes.clone()))
        .unwrap()
        .model;
    let instance = moving(&mut scene, &device, &queue, model);
    let joints = [Mat4::from_rotation_translation(
        Quat::from_rotation_x(0.6) * Quat::from_rotation_y(-0.4),
        Vec3::new(0.2, 0., -0.5),
    )];
    let weights = [1., 1.];
    scene
        .set_instance_deformation(&queue, instance, &joints, &weights)
        .unwrap();
    let observed = deformed(&device, &queue, &mut scene, instance, 8);
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        for (v, ((_, expected, _), _)) in cpu_blend(mesh, &joints, &weights).into_iter().enumerate()
        {
            let n = observed[mesh_index * 4 + v].1;
            assert!(
                (n - expected).length() <= 3e-4,
                "mesh {mesh_index} vertex {v}: normal {n}, expected {expected}"
            );
        }
    }
}

// Plausible defects: a deforming model's rigid mesh dispatched on every
// frame its deformation changes, rewriting rest vertices its slots already
// hold; or skipped before both position slots hold it, so a frame showing
// the other slot draws zeros or another instance's freed words. The
// oracles: the rigid quad's rest vertices (positions exact, normals within
// the Vertex encoding's 0.01°) in each submitted frame, including a repeated
// pose between two edits; the morphed quad at its weight's displacement; and
// the dispatches: both meshes until a submitted frame has written each
// slot, then the morphed mesh alone.
#[test]
fn a_deforming_models_rigid_mesh_is_written_once_into_each_slot() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let lift = MorphTarget {
        weight: 0,
        deltas: vec![
            MorphDelta {
                position: [0., 0.1, 0.],
                normal: [0.; 3],
                tangent: [0.; 3],
            };
            4
        ],
    };
    let morphed = quad(
        0.,
        -2.,
        0.5,
        MeshDeformation {
            influences: Vec::new(),
            morph_targets: vec![lift],
        },
    );
    let rigid = quad(2., -3., 0.25, MeshDeformation::default());
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, asset(vec![morphed.clone(), rigid.clone()]))
        .unwrap()
        .model;
    let instance = moving(&mut scene, &device, &queue, model);
    // A held pose must leave the previous slot in place. Otherwise
    // every idle skinned layer consumes a motion footprint draw.
    for (frame, (weight, dispatches)) in [(1., 2), (2., 2), (2., 0), (3., 1), (4., 1)]
        .into_iter()
        .enumerate()
    {
        scene
            .set_instance_deformation(&queue, instance, &[], &[weight])
            .unwrap();
        let observed = deformed(&device, &queue, &mut scene, instance, 8);
        assert_eq!(scene.deformations.len(), dispatches, "frame {frame}");
        for (v, vertex) in morphed.vertices.iter().enumerate() {
            let expected = Vec3::from_array(vertex.position) + Vec3::Y * 0.1 * weight;
            let p = observed[v].0;
            assert!(
                close(p.extend(0.), expected.extend(0.)),
                "frame {frame}, morphed vertex {v}: position {p}, expected {expected}"
            );
        }
        for (v, vertex) in rigid.vertices.iter().enumerate() {
            let (p, n, _) = observed[4 + v];
            assert!(
                p == Vec3::from_array(vertex.position)
                    && (n - Vec3::from_array(vertex.normal)).length() <= 3e-4,
                "frame {frame}, rigid vertex {v}: position {p}, normal {n}"
            );
        }
        scene.finish_open_frame();
    }
}
