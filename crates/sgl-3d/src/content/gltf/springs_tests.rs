//! `VRMC_springBone` 1.0 glTF import, extension policy, topology validation,
//! and solver integration tests.
use std::f32::consts::FRAC_PI_2;

use glam::{Mat4, Quat, Vec3};
use serde_json::{Value, json};
use wasm_bindgen_test::wasm_bindgen_test;

use super::rig_tests::Buffer;
use super::{Ignored, load_slice};
use crate::animation::Pose;
use crate::deformation::{JointMatrices, Rig};
use crate::spring_bones::{ColliderShape, SpringBones};

/// Minimal static triangle GLB with caller-supplied `nodes`, scene `roots`,
/// and arbitrary extra top-level glTF fields (merged via `edit`).
fn spring_glb(nodes: Value, roots: Value, edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let mut buffer = Buffer::default();
    let positions = buffer.floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3", 3);
    let normals = buffer.floats(&[0., 0., 1., 0., 0., 1., 0., 0., 1.], "VEC3", 3);
    let mut doc = json!({
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {"POSITION": positions, "NORMAL": normals}}]}],
        "nodes": nodes,
        "scenes": [{"nodes": roots}],
        "scene": 0
    });
    edit(&mut doc);
    buffer.glb(doc)
}

fn node_world_pos(rig: &Rig, pose: &Pose, world: Mat4, target: usize) -> Vec3 {
    let mut locals = Vec::new();
    pose.local_matrices(&mut locals);
    let mut globals = vec![None; rig.nodes.len()];
    let mut chain = Vec::new();
    let global = rig
        .global(target, &locals, &mut globals, &mut chain)
        .expect("node composes");
    world.transform_point3(global.w_axis.truncate())
}

// Oracle: `VRMC_springBone` indices address `Rig::nodes` directly regardless of
// `skin.joints` order; unskinned endpoints supply bone length; skipped
// intermediate nodes keep their animated rotation while their composed offset
// defines the bone axis; unrelated `extras` and other extensions are preserved.
#[wasm_bindgen_test(unsupported = test)]
fn node_indices_are_independent_of_skin_order_with_unskinned_endpoints_and_skipped_nodes() {
    let mut buffer = Buffer::default();
    let positions = buffer.floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3", 3);
    let normals = buffer.floats(&[0., 0., 1., 0., 0., 1., 0., 0., 1.], "VEC3", 3);
    let joints_attr = buffer.integers(
        &[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        5123,
        false,
        "VEC4",
        4,
    );
    let weights_attr = buffer.floats(&[1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0.], "VEC4", 4);
    let mut ibms = Vec::new();
    for _ in 0..2 {
        ibms.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
    }
    let ibm = buffer.floats(&ibms, "MAT4", 16);

    // Hierarchy:
    // 0: mesh node (skinned to skin 0)
    // 1: root -> children [2]
    // 2: spring_root (skin joint 1!) -> children [3]
    // 3: skipped_mid (NOT in skin, NOT in spring joints! Rotated +90 deg about Z, trans (0, -0.1, 0)) -> children [4]
    // 4: unskinned_tip (NOT in skin, trans (0.2, 0, 0) in node 3's space -> (0, 0.2, 0) in node 2's space)
    // Total offset of node 4 in node 2's space: (0, -0.1, 0) + R_z(+90 deg) * (0.2, 0, 0) = (0, 0.1, 0).
    let rot_z_90 = Quat::from_rotation_z(FRAC_PI_2).to_array();
    let glb = buffer.glb(json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["VRMC_springBone", "VENDOR_other_ext"],
        "extras": {"gameTag": 42},
        "extensions": {
            "VENDOR_other_ext": {"flag": true},
            "VRMC_springBone": {
                "specVersion": "1.0",
                "extras": {"author": "test"},
                "springs": [{
                    "name": "skipped_tail",
                    "joints": [
                        {"node": 2, "stiffness": 1.0, "dragForce": 0.4, "gravityPower": 1.0, "gravityDir": [1.0, 0.0, 0.0]},
                        {"node": 4}
                    ]
                }]
            }
        },
        "meshes": [{"primitives": [{
            "attributes": {
                "POSITION": positions, "NORMAL": normals,
                "JOINTS_0": joints_attr, "WEIGHTS_0": weights_attr
            }
        }]}],
        // Skin joints intentionally reverse/omit nodes: joint 0 = node 1, joint 1 = node 2.
        "skins": [{"joints": [1, 2], "inverseBindMatrices": ibm}],
        "nodes": [
            {"name": "mesh", "mesh": 0, "skin": 0},
            {"name": "root", "children": [2]},
            {"name": "spring_root", "translation": [0., 1., 0.], "children": [3]},
            {"name": "skipped_mid", "translation": [0., -0.1, 0.], "rotation": rot_z_90, "children": [4]},
            {"name": "unskinned_tip", "translation": [0.2, 0., 0.]}
        ],
        "scenes": [{"nodes": [0, 1]}],
        "scene": 0
    }));

    let asset = load_slice(&glb).expect("valid VRMC_springBone with skipped node loads");
    assert_eq!(
        asset.ignored,
        vec![Ignored::Extension("VENDOR_other_ext".into())]
    );
    assert_eq!(asset.rig.springs.springs.len(), 1);
    assert_eq!(asset.rig.springs.springs[0].joints[0].node, 2);
    assert_eq!(asset.rig.springs.springs[0].joints[1].node, 4);

    let rig = &asset.rig;
    let mut solver = SpringBones::from_rig(rig, &[]).expect("compiles");
    let mut pose = Pose::rest(rig);
    let skipped_rot_before = pose.nodes[3].rotation;
    for _ in 0..240 {
        pose = Pose::rest(rig);
        solver.step(rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, 1. / 60.);
    }
    // Skipped node 3 keeps its animated rotation untouched.
    assert_eq!(pose.nodes[3].rotation, skipped_rot_before);
    // Rest offset of node 4 in node 2's space is (0, +0.1, 0) (unit +Y, length 0.1).
    // With stiffness = 1 along +Y and gravity = 1 along +X, equilibrium is normalize(+Y + +X).
    let head = node_world_pos(rig, &pose, Mat4::IDENTITY, 2);
    let tail = node_world_pos(rig, &pose, Mat4::IDENTITY, 4);
    let dir = (tail - head).normalize();
    let expected = Vec3::new(1., 1., 0.).normalize();
    assert!(
        dir.angle_between(expected) < 1e-3,
        "expected {expected}, got {dir} (tail={tail}, head={head})"
    );
    assert!(((tail - head).length() - 0.1).abs() < 1e-4);

    // Animate the skipped node to -90 degrees. Its offset and the rotated
    // child now both point down, so the reach is 0.3 and stiffness pulls -Y.
    let animated = Quat::from_rotation_z(-FRAC_PI_2);
    for _ in 0..240 {
        pose = Pose::rest(rig);
        pose.nodes[3].rotation = animated;
        solver.step(rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, 1. / 60.);
    }
    assert_eq!(pose.nodes[3].rotation, animated);
    let tail = node_world_pos(rig, &pose, Mat4::IDENTITY, 4);
    let expected = Vec3::Y + Vec3::new(1., -1., 0.).normalize() * 0.3;
    assert!(tail.abs_diff_eq(expected, 1e-4), "{tail} vs {expected}");

    // Joint matrices still compose cleanly.
    let mut locals = Vec::new();
    let mut jm = JointMatrices::new();
    pose.local_matrices(&mut locals);
    rig.joint_matrices(&locals, &mut jm).unwrap();
    assert_eq!(jm.matrices().len(), 2);
}

// Oracle: a static GLB with no skins, animations or morph targets still retains
// `Rig::nodes` in glTF order when `VRMC_springBone` defines springs or colliders;
// a version-only extension leaves `Rig` empty; a 1-joint spring loads as inert.
#[wasm_bindgen_test(unsupported = test)]
fn static_spring_only_glb_version_only_and_singleton_spring() {
    // 1. Static GLB with only a spring chain and collider (no skin/anim/morph).
    let glb = spring_glb(
        json!([
            {"name": "mesh", "mesh": 0, "children": [1]},
            {"name": "root", "translation": [0., 1., 0.], "children": [2]},
            {"name": "tip", "translation": [0., -0.3, 0.]}
        ]),
        json!([0]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 0, "shape": {"sphere": {"offset": [0., 0., 0.], "radius": 0.1}}}],
                    "colliderGroups": [{"name": "g", "colliders": [0]}],
                    "springs": [{
                        "joints": [
                            {"node": 1, "stiffness": 1.0, "gravityPower": 1.0, "gravityDir": [1., 0., 0.]},
                            {"node": 2}
                        ],
                        "colliderGroups": [0]
                    }]
                }
            });
        },
    );
    let asset = load_slice(&glb).expect("static spring-only GLB loads");
    assert!(asset.ignored.is_empty());
    assert_eq!(asset.rig.nodes.len(), 3);
    assert_eq!(asset.rig.nodes[1].name.as_deref(), Some("root"));
    assert_eq!(asset.rig.nodes[2].parent, Some(1));
    assert!(asset.rig.joints.is_empty());
    let mut solver = SpringBones::from_rig(&asset.rig, &[]).unwrap();
    let mut pose = Pose::rest(&asset.rig);
    for _ in 0..120 {
        pose = Pose::rest(&asset.rig);
        solver.step(&asset.rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, 1. / 60.);
    }
    let tip = node_world_pos(&asset.rig, &pose, Mat4::IDENTITY, 2);
    assert!(tip.x > 0.1, "expected gravity +X swing, got tip={tip}");

    // 2. Collider-only VRMC_springBone (no springs) also retains Rig::nodes.
    let collider_only = spring_glb(
        json!([{"name": "mesh", "mesh": 0}, {"name": "body"}]),
        json!([0, 1]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 1, "shape": {"sphere": {"radius": 0.2}}}]
                }
            });
        },
    );
    let asset = load_slice(&collider_only).unwrap();
    assert_eq!(asset.rig.nodes.len(), 2);
    assert_eq!(asset.rig.springs.colliders.len(), 1);
    assert!(asset.rig.springs.springs.is_empty());

    // 3. Version-only extension loads cleanly with empty Rig::springs and no ignored entry.
    let version_only = spring_glb(json!([{"mesh": 0}]), json!([0]), |doc| {
        doc["extensionsUsed"] = json!(["VRMC_springBone"]);
        doc["extensions"] = json!({"VRMC_springBone": {"specVersion": "1.0"}});
    });
    let asset = load_slice(&version_only).unwrap();
    assert!(asset.ignored.is_empty());
    assert!(asset.rig.nodes.is_empty());
    assert!(asset.rig.springs.springs.is_empty());

    // 4. 1-joint singleton spring loads cleanly and is inert (no synthetic tip invented).
    let singleton = spring_glb(
        json!([{"mesh": 0, "children": [1]}, {"name": "lone", "translation": [0., 1., 0.]}]),
        json!([0]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{
                        "joints": [{"node": 1, "stiffness": 0.0, "gravityPower": 5.0}]
                    }]
                }
            });
        },
    );
    let asset = load_slice(&singleton).unwrap();
    assert_eq!(asset.rig.nodes.len(), 2);
    let mut solver = SpringBones::from_rig(&asset.rig, &[]).unwrap();
    let rest = Pose::rest(&asset.rig);
    let mut pose = rest.clone();
    solver.step(
        &asset.rig,
        &mut pose,
        Mat4::from_translation(Vec3::X * 5.),
        Vec3::new(10., -10., 0.),
        1. / 60.,
    );
    assert_eq!(pose, rest, "1-joint spring must stay inert");
}

// Oracle: VRM 1.0 joint defaults, per-joint distinct parameters, unnormalized
// `gravityDir * gravityPower` product, and unused terminal-joint parameters
// verified tick-by-tick against analytic vectors.
#[wasm_bindgen_test(unsupported = test)]
fn vrmc_defaults_per_joint_parameters_and_unused_terminal_joint() {
    let glb = spring_glb(
        json!([
            {"mesh": 0, "children": [1, 4]},
            {"name": "j0", "translation": [0., 1., 0.], "children": [2]},
            {"name": "j1", "translation": [0., -0.5, 0.], "children": [3]},
            {"name": "j2_term", "translation": [0., -0.5, 0.]},
            {"name": "def0", "translation": [1., 1., 0.], "children": [5]},
            {"name": "def1", "translation": [0., -0.5, 0.]}
        ]),
        json!([0]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [
                        {
                            "name": "per_joint",
                            "joints": [
                                {
                                    "node": 1,
                                    "stiffness": 1.0,
                                    "dragForce": 0.2,
                                    "gravityPower": 0.5,
                                    // Non-unit gravityDir: product must be (1.0, -1.5, 0.0) without normalization!
                                    "gravityDir": [2.0, -3.0, 0.0],
                                    "hitRadius": 0.04
                                },
                                {
                                    "node": 2,
                                    "stiffness": 2.0,
                                    "dragForce": 0.8,
                                    "gravityPower": 2.0,
                                    "gravityDir": [0.0, 0.0, 1.0],
                                    "hitRadius": 0.01
                                },
                                {
                                    // Extreme terminal joint settings: validated, never simulated!
                                    "node": 3,
                                    "stiffness": 1000.0,
                                    "dragForce": 0.0,
                                    "gravityPower": 999.0,
                                    "gravityDir": [-5.0, 5.0, 5.0],
                                    "hitRadius": 50.0
                                }
                            ]
                        },
                        {
                            "name": "defaults",
                            "joints": [
                                {"node": 4},
                                {"node": 5}
                            ]
                        }
                    ]
                }
            });
        },
    );
    let asset = load_slice(&glb).unwrap();
    let s0 = &asset.rig.springs.springs[0];
    assert_eq!(s0.joints[0].gravity, Vec3::new(1.0, -1.5, 0.0));
    assert_eq!(s0.joints[0].stiffness, 1.0);
    assert_eq!(s0.joints[0].drag, 0.2);
    assert_eq!(s0.joints[0].radius, 0.04);
    assert_eq!(s0.joints[1].gravity, Vec3::new(0.0, 0.0, 2.0));
    assert_eq!(s0.joints[1].stiffness, 2.0);
    assert_eq!(s0.joints[1].drag, 0.8);
    assert_eq!(s0.joints[1].radius, 0.01);

    let s1 = &asset.rig.springs.springs[1];
    assert_eq!(s1.joints[0].stiffness, 1.0);
    assert_eq!(s1.joints[0].drag, 0.5);
    assert_eq!(s1.joints[0].gravity, Vec3::ZERO);
    assert_eq!(s1.joints[0].radius, 0.0);

    // Tick-by-tick check for bone 0 (j0 -> j1) and bone 1 (j1 -> j2_term):
    // Fixed-step interpolation writes `slerp(previous_turn, turn, elapsed / dt)`,
    // so call 2 (`elapsed = 0`) exposes tick 1's exact solved pose and call 3
    // exposes tick 2's exact solved pose.
    let mut solver = SpringBones::from_rig(&asset.rig, &[]).unwrap();
    let dt = 1. / 60.;
    let head0 = Vec3::new(0., 1., 0.);
    let t0 = Vec3::new(0., 0.5, 0.);
    let mut pose = Pose::rest(&asset.rig);
    solver.step(&asset.rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, dt);
    pose = Pose::rest(&asset.rig);
    solver.step(&asset.rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, dt);
    // Tick 1 analytic for bone 0:
    // next1 = t0 + 0 + (0, -1, 0) * (1.0 * dt) + (1.0, -1.5, 0.0) * dt
    let t1 = head0 + (t0 + Vec3::new(1.0, -2.5, 0.0) * dt - head0).normalize() * 0.5;
    let actual_t1 = node_world_pos(&asset.rig, &pose, Mat4::IDENTITY, 2);
    assert!(
        actual_t1.abs_diff_eq(t1, 1e-5),
        "tick 1 j1 mismatch: actual={actual_t1}, expected={t1}"
    );
    // Tick 2 analytic for bone 0 (includes Verlet velocity scaled by 1 - drag = 0.8):
    pose = Pose::rest(&asset.rig);
    solver.step(&asset.rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, dt);
    let next2 = t1 + (t1 - t0) * (1. - 0.2) + Vec3::new(1.0, -2.5, 0.0) * dt;
    let t2 = head0 + (next2 - head0).normalize() * 0.5;
    let actual_t2 = node_world_pos(&asset.rig, &pose, Mat4::IDENTITY, 2);
    assert!(
        actual_t2.abs_diff_eq(t2, 1e-5),
        "tick 2 j1 mismatch: actual={actual_t2}, expected={t2}"
    );
    // Bone 1 (j1 -> j2_term) uses j1's parameters (gravity +2Z, stiffness 2), NOT j2_term's!
    let actual_j2 = node_world_pos(&asset.rig, &pose, Mat4::IDENTITY, 3);
    assert!(
        actual_j2.z > 0.01,
        "bone 1 should pull along +Z from j1's gravity, got {actual_j2}"
    );
    // Terminal node 3 is never turned by the solver.
    assert_eq!(pose.nodes[3].rotation, Quat::IDENTITY);
}

// Oracle: glTF 2.0 extension policy for `VRMC_springBone`:
// - v1.0 optional or required -> imported, not in `Asset::ignored`.
// - unsupported version optional -> skipped, listed once in `Asset::ignored`.
// - unsupported version required -> rejected before clearing `extensionsRequired`.
#[wasm_bindgen_test(unsupported = test)]
fn extension_policy_handles_v1_required_and_unsupported_versions() {
    let nodes = json!([
        {"mesh": 0, "children": [1]},
        {"translation": [0., 1., 0.], "children": [2]},
        {"translation": [0., -0.2, 0.]}
    ]);
    // 1. Valid 1.0 in extensionsRequired -> loads cleanly, nothing ignored.
    let required_v1 = spring_glb(nodes.clone(), json!([0]), |doc| {
        doc["extensionsUsed"] = json!(["VRMC_springBone"]);
        doc["extensionsRequired"] = json!(["VRMC_springBone"]);
        doc["extensions"] = json!({
            "VRMC_springBone": {
                "specVersion": "1.0",
                "springs": [{"joints": [{"node": 1}, {"node": 2}]}]
            }
        });
    });
    let asset = load_slice(&required_v1).expect("required VRMC_springBone 1.0 loads");
    assert!(asset.ignored.is_empty());
    assert_eq!(asset.rig.springs.springs.len(), 1);

    // 2. Unsupported 2.0 optional (even if listed twice in extensionsUsed) -> skipped, listed ONCE.
    let optional_v2 = spring_glb(nodes.clone(), json!([0]), |doc| {
        doc["extensionsUsed"] = json!(["VRMC_springBone", "VRMC_springBone"]);
        doc["extensions"] = json!({
            "VRMC_springBone": {
                "specVersion": "2.0",
                "springs": "future-schema-not-parsed"
            }
        });
    });
    let asset = load_slice(&optional_v2).expect("optional unsupported specVersion loads");
    assert_eq!(
        asset.ignored,
        vec![Ignored::Extension("VRMC_springBone".into())]
    );
    assert!(asset.rig.springs.springs.is_empty());
    assert!(asset.rig.nodes.is_empty());

    // 3. Unsupported 2.0 required -> rejected before clearing extensionsRequired.
    let required_v2 = spring_glb(nodes, json!([0]), |doc| {
        doc["extensionsUsed"] = json!(["VRMC_springBone"]);
        doc["extensionsRequired"] = json!(["VRMC_springBone"]);
        doc["extensions"] = json!({
            "VRMC_springBone": {"specVersion": "2.0"}
        });
    });
    let err = load_slice(&required_v2)
        .err()
        .expect("required unsupported version must fail")
        .to_string();
    assert!(
        err.contains("VRMC_springBone") && err.contains("2.0"),
        "unexpected error: {err}"
    );
}

// Oracle: coincident capsule endpoints (`offset == tail`) import cleanly and
// collide identically to a sphere; colliderGroups wire exact indices.
#[wasm_bindgen_test(unsupported = test)]
fn coincident_capsule_and_collider_group_import() {
    let glb = spring_glb(
        json!([
            {"mesh": 0, "children": [1]},
            {"translation": [0., 1., 0.], "children": [2]},
            {"translation": [0., -0.2, 0.]}
        ]),
        json!([0]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [
                        {"node": 0, "shape": {"capsule": {"offset": [0., 0.8, 0.], "tail": [0., 0.8, 0.], "radius": 0.1}}},
                        {"node": 0, "shape": {"sphere": {}}}
                    ],
                    "colliderGroups": [{"name": "cg0", "colliders": [0, 1]}],
                    "springs": [{"joints": [{"node": 1}, {"node": 2}], "colliderGroups": [0]}]
                }
            });
        },
    );
    let asset = load_slice(&glb).unwrap();
    assert_eq!(
        asset.rig.springs.colliders[0].shape,
        ColliderShape::Capsule {
            head: Vec3::new(0., 0.8, 0.),
            tail: Vec3::new(0., 0.8, 0.),
            radius: 0.1,
        }
    );
    assert_eq!(
        asset.rig.springs.colliders[1].shape,
        ColliderShape::Sphere {
            center: Vec3::ZERO,
            radius: 0.0,
        }
    );
    assert_eq!(asset.rig.springs.collider_groups[0].colliders, vec![0, 1]);
}

// Oracle: every malformed VRMC_springBone 1.0 document fails regardless of
// optionality, with diagnostics naming `VRMC_springBone` and the offending
// element/field.
#[wasm_bindgen_test(unsupported = test)]
fn malformed_vrmc_spring_bone_cases_are_rejected_with_diagnostics() {
    // Tree: 0 -> 1 -> 2 -> 3, and 0 -> 4 -> 5
    let nodes = json!([
        {"mesh": 0, "children": [1, 4]},
        {"name": "n1", "translation": [0., 1., 0.], "children": [2]},
        {"name": "n2", "translation": [0., -0.2, 0.], "children": [3]},
        {"name": "n3", "translation": [0., -0.2, 0.]},
        {"name": "n4", "translation": [1., 1., 0.], "children": [5]},
        {"name": "n5", "translation": [0., -0.2, 0.]}
    ]);

    let expect_err = |label: &str, needle: &str, edit: Box<dyn FnOnce(&mut Value)>| {
        let glb = spring_glb(nodes.clone(), json!([0]), edit);
        let err = load_slice(&glb)
            .err()
            .unwrap_or_else(|| panic!("case '{label}' unexpectedly succeeded"))
            .to_string();
        assert!(
            err.contains("VRMC_springBone") && err.contains(needle),
            "case '{label}': expected '{needle}' in error: {err}"
        );
    };

    // 1. In extensionsRequired without extensionsUsed.
    expect_err(
        "required_without_used",
        "extensionsUsed",
        Box::new(|doc| {
            doc["extensionsRequired"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {"specVersion": "1.0"}});
        }),
    );
    // 2. Undeclared payload.
    expect_err(
        "undeclared_payload",
        "extensionsUsed",
        Box::new(|doc| {
            doc["extensions"] = json!({"VRMC_springBone": {"specVersion": "1.0"}});
        }),
    );
    // 3. Declared without payload.
    expect_err(
        "missing_payload",
        "payload",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
        }),
    );
    // 4. Missing specVersion.
    expect_err(
        "missing_spec_version",
        "specVersion",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {}});
        }),
    );
    // 5. Non-string specVersion (null / number).
    expect_err(
        "null_spec_version",
        "specVersion",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {"specVersion": null}});
        }),
    );
    expect_err(
        "number_spec_version",
        "specVersion",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {"specVersion": 1.0}});
        }),
    );
    // 6. Present empty arrays.
    for field in ["colliders", "colliderGroups", "springs"] {
        let f = field.to_owned();
        expect_err(
            &format!("empty_{field}"),
            field,
            Box::new(move |doc| {
                doc["extensionsUsed"] = json!(["VRMC_springBone"]);
                doc["extensions"] = json!({"VRMC_springBone": {"specVersion": "1.0", f: []}});
            }),
        );
    }
    // 7. Explicit null on optional typed fields.
    expect_err(
        "null_springs",
        "springs",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {"specVersion": "1.0", "springs": null}});
        }),
    );
    expect_err(
        "null_center",
        "center",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}], "center": null}]
                }
            });
        }),
    );
    expect_err(
        "null_hit_radius",
        "hitRadius",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1, "hitRadius": null}]}]
                }
            });
        }),
    );
    // 8. Collider shape exclusivity (both or neither).
    expect_err(
        "both_shapes",
        "colliders[0].shape",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 0, "shape": {"sphere": {}, "capsule": {}}}]
                }
            });
        }),
    );
    expect_err(
        "neither_shape",
        "colliders[0].shape",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 0, "shape": {}}]
                }
            });
        }),
    );
    // 9. Out-of-range collider/group/node indices (including unused collider/group!).
    expect_err(
        "unused_collider_bad_node",
        "colliders[0].node",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 99, "shape": {"sphere": {}}}]
                }
            });
        }),
    );
    expect_err(
        "unused_group_bad_collider",
        "colliderGroups[0].colliders[0]",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 0, "shape": {"sphere": {}}}],
                    "colliderGroups": [{"colliders": [1]}]
                }
            });
        }),
    );
    expect_err(
        "spring_bad_group",
        "springs[0].colliderGroups[0]",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}], "colliderGroups": [0]}]
                }
            });
        }),
    );
    // 10. Out-of-bounds joint values & gravityDir*gravityPower overflow.
    expect_err(
        "drag_above_one",
        "dragForce",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1, "dragForce": 1.1}]}]
                }
            });
        }),
    );
    expect_err(
        "negative_stiffness",
        "stiffness",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1, "stiffness": -0.1}]}]
                }
            });
        }),
    );
    expect_err(
        "gravity_product_overflow",
        "gravityDir",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1, "gravityDir": [1e25, 0.0, 0.0], "gravityPower": 1e20}]}]
                }
            });
        }),
    );
    expect_err(
        "f32_overflow_radius",
        "radius",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 0, "shape": {"sphere": {"radius": 1e40}}}]
                }
            });
        }),
    );
    for (field, value) in [("dragForce", 1.00000001), ("stiffness", -1e-50)] {
        expect_err(
            "out of bounds before rounding",
            field,
            Box::new(move |doc| {
                doc["extensionsUsed"] = json!(["VRMC_springBone"]);
                doc["extensions"] = json!({"VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1, (field): value}]}]
                }});
            }),
        );
    }
    // 11. Non-descendant consecutive joints (sibling 4 after 1, or self 1 after 1).
    expect_err(
        "non_descendant_sibling",
        "springs[0].joints[1].node",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}, {"node": 4}]}]
                }
            });
        }),
    );
    expect_err(
        "duplicate_self_joint",
        "springs[0].joints[1].node",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}, {"node": 1}]}]
                }
            });
        }),
    );
    // 12. Overlapping joint paths via skipped intermediate node (spring 0 is [1, 3] skipping 2; spring 1 starts at 2).
    expect_err(
        "overlap_skipped_intermediate",
        "springs[1].joints[0].node",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [
                        {"joints": [{"node": 1}, {"node": 3}]},
                        {"joints": [{"node": 2}]}
                    ]
                }
            });
        }),
    );
    // 13. Illegal centers: not ancestor (node 4 for spring [1, 2]), or belongs to / descends from another spring.
    expect_err(
        "center_not_ancestor",
        "springs[0].center",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}, {"node": 2}], "center": 4}]
                }
            });
        }),
    );
    expect_err(
        "center_on_other_spring",
        "springs[1].center",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [
                        {"joints": [{"node": 1}, {"node": 2}]},
                        {"joints": [{"node": 3}], "center": 2}
                    ]
                }
            });
        }),
    );
    expect_err(
        "center_descends_from_other_spring",
        "springs[1].center",
        Box::new(|doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [
                        {"joints": [{"node": 1}, {"node": 2}]},
                        {"joints": [{"node": 3}], "center": 3}
                    ]
                }
            });
        }),
    );
}

// Oracle: non-decomposable (zero-scale matrix) transform on any relevant
// spring joint, skipped intermediate, center, or collider node (even unused)
// is rejected, while an unrelated helper node still loads.
#[wasm_bindgen_test(unsupported = test)]
fn non_decomposable_relevant_spring_or_collider_node_is_rejected() {
    let collapsed = json!([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1]);
    // Zero-scale skipped intermediate node 2 between joints 1 and 3.
    let bad_skipped = spring_glb(
        json!([
            {"mesh": 0, "children": [1]},
            {"name": "root", "children": [2]},
            {"name": "bad_mid", "matrix": collapsed.clone(), "children": [3]},
            {"name": "tip", "translation": [0., -0.2, 0.]}
        ]),
        json!([0]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}, {"node": 3}]}]
                }
            });
        },
    );
    let err = load_slice(&bad_skipped).err().unwrap().to_string();
    assert!(err.contains("node 2 (bad_mid)"), "{err}");

    // Zero-scale unused collider node 1.
    let bad_collider = spring_glb(
        json!([
            {"mesh": 0},
            {"name": "bad_col", "matrix": collapsed.clone()}
        ]),
        json!([0, 1]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [{"node": 1, "shape": {"sphere": {"radius": 0.1}}}]
                }
            });
        },
    );
    let err = load_slice(&bad_collider).err().unwrap().to_string();
    assert!(err.contains("node 1 (bad_col)"), "{err}");

    // Zero-scale unrelated helper node 3 still loads cleanly.
    let unrelated = spring_glb(
        json!([
            {"mesh": 0, "children": [1]},
            {"name": "root", "children": [2]},
            {"name": "tip", "translation": [0., -0.2, 0.]},
            {"name": "helper", "matrix": collapsed}
        ]),
        json!([0, 3]),
        |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "springs": [{"joints": [{"node": 1}, {"node": 2}]}]
                }
            });
        },
    );
    assert!(load_slice(&unrelated).is_ok());
}

#[wasm_bindgen_test(unsupported = test)]
fn sheared_joint_skipped_node_and_unused_collider_are_not_trs() {
    for index in [1, 2, 4] {
        let mut nodes = json!([
            {"mesh": 0}, {"children": [2]}, {"children": [3]},
            {"translation": [0., -1., 0.]}, {}
        ]);
        nodes[index]["matrix"] = json!([1, 0, 0, 0, 0.25, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        let glb = spring_glb(nodes, json!([0, 1, 4]), |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {
                "specVersion": "1.0",
                "springs": [{"joints": [{"node": 1}, {"node": 3}]}],
                "colliders": [{"node": 4, "shape": {"sphere": {}}}]
            }});
        });
        let err = load_slice(&glb).err().unwrap().to_string();
        assert!(
            err.contains(&format!("node {index} (")) && err.contains("decompose"),
            "{err}"
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn retained_spring_metadata_consumes_the_decoded_budget() {
    use super::{LoadBudget, LoadOptions, load_slice_with_options};
    let load = |name: &str, indices: Vec<usize>, limit| {
        let glb = spring_glb(json!([{"mesh": 0}]), json!([0]), |doc| {
            doc["extensionsUsed"] = json!(["VRMC_springBone"]);
            doc["extensions"] = json!({"VRMC_springBone": {
                "specVersion": "1.0",
                "colliders": [{"node": 0, "shape": {"sphere": {}}}],
                "colliderGroups": [{"name": "group", "colliders": indices}],
                "springs": [{"name": name, "joints": [{"node": 0}], "colliderGroups": [0]}]
            }});
        });
        load_slice_with_options(
            &glb,
            LoadOptions {
                budget: LoadBudget::new(1 << 20, limit).unwrap(),
                ..Default::default()
            },
        )
    };
    load("small", vec![0], 1024).unwrap();
    for (name, indices) in [("a".repeat(2048), vec![0]), ("small".into(), vec![0; 512])] {
        let err = load(&name, indices.clone(), 1024)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("decoded load budget"), "{err}");
        load(&name, indices, 8192).unwrap();
    }
}

fn extended_collider_glb(shape: Value, required: bool) -> Vec<u8> {
    spring_glb(json!([{"mesh":0}]), json!([0]), |doc| {
        doc["extensionsUsed"] = json!(["VRMC_springBone", "VRMC_springBone_extended_collider"]);
        if required {
            doc["extensionsRequired"] = doc["extensionsUsed"].clone();
        }
        doc["extensions"] = json!({"VRMC_springBone": {
            "specVersion":"1.0",
            "colliders":[{
                "node":0,
                "shape":{"sphere":{"radius":1000., "offset":[0.,0.,-1000.]}},
                "extensions":{"VRMC_springBone_extended_collider":{
                    "specVersion":"1.0", "shape":shape
                }}
            }]
        }});
    })
}

#[wasm_bindgen_test(unsupported = test)]
fn extended_planes_override_the_base_collider_and_require_unit_normals() {
    for required in [false, true] {
        for (plane, offset, normal) in [
            (json!({}), Vec3::ZERO, Vec3::Z),
            (
                json!({"offset":[1.,0.,0.], "normal":[0.,1.,0.]}),
                Vec3::X,
                Vec3::Y,
            ),
        ] {
            let glb = extended_collider_glb(json!({"plane":plane}), required);
            let asset = load_slice(&glb).unwrap();
            assert!(asset.ignored.is_empty(), "{:?}", asset.ignored);
            assert_eq!(
                asset.rig.springs.colliders[0].shape,
                ColliderShape::Plane { offset, normal }
            );
        }
        for normal in [[0.; 3], [0., 2., 0.]] {
            let glb = extended_collider_glb(json!({"plane":{"normal":normal}}), required);
            let error = load_slice(&glb).err().unwrap().to_string();
            assert!(error.contains("plane.normal"), "{error}");
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn unsupported_inside_colliders_only_fall_back_when_optional() {
    let shape = json!({"sphere":{"inside":true, "radius":1.}});
    let asset = load_slice(&extended_collider_glb(shape.clone(), false)).unwrap();
    assert_eq!(
        asset.ignored,
        [Ignored::Extension(
            "VRMC_springBone_extended_collider".into()
        )]
    );
    assert!(matches!(
        asset.rig.springs.colliders[0].shape,
        ColliderShape::Sphere { radius: 1000., .. }
    ));
    assert!(load_slice(&extended_collider_glb(shape, true)).is_err());
}
