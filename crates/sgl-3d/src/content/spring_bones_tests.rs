//! Spring-bone chains judged by the rig's geometry and by closed forms
//! worked by hand from the Verlet update, never by the solver's own output.
use std::f32::consts::{FRAC_PI_4, PI};

use glam::{Mat4, Quat, Vec3, Vec4};
use wasm_bindgen_test::wasm_bindgen_test;

use super::{
    Chain, ChainField, Collider, ColliderGroup, ColliderShape, Sheet, Spring, SpringBones,
    SpringBonesError, SpringJoint, SpringSystem,
};
use crate::animation::Pose;
use crate::deformation::{Joint, JointMatrices, MorphWeight, Node, Rig, Transform};

/// A frame at 60 Hz.
const FRAME: f32 = 1. / 60.;

fn node(parent: Option<usize>, translation: Vec3, rotation: Quat) -> Node {
    Node {
        name: None,
        parent,
        rest: Transform {
            translation,
            rotation,
            scale: Vec3::ONE,
        },
    }
}

/// A body at the asset's origin (node 0) and a chain from `(0, 1, 0)`
/// (node 1) through one node per entry of `bones`, each its translation
/// from the node before it, at rest unrotated. Every node is a joint with
/// an identity inverse bind matrix, so the joint matrices are the nodes'
/// transforms in the asset's space.
fn rig(bones: &[Vec3]) -> Rig {
    let mut nodes = vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
    ];
    for (index, &bone) in bones.iter().enumerate() {
        nodes.push(node(Some(index + 1), bone, Quat::IDENTITY));
    }
    with_joints(nodes)
}

fn with_joints(nodes: Vec<Node>) -> Rig {
    Rig {
        joints: (0..nodes.len())
            .map(|node| Joint {
                node,
                inverse_bind: Mat4::IDENTITY,
            })
            .collect(),
        nodes,
        ..Default::default()
    }
}

/// The chain over every node from 1 on.
fn chain(rig: &Rig) -> Chain {
    Chain {
        nodes: (1..rig.nodes.len()).collect(),
        ..Chain::default()
    }
}

/// Each node's position in the world under `world`.
fn positions(rig: &Rig, pose: &Pose, world: Mat4) -> Vec<Vec3> {
    let mut locals = Vec::new();
    let mut joints = JointMatrices::new();
    pose.local_matrices(&mut locals);
    rig.joint_matrices(&locals, &mut joints).unwrap();
    joints
        .matrices()
        .iter()
        .map(|matrix| world.transform_point3(matrix.w_axis.truncate()))
        .collect()
}

/// Steps `springs` for `frames` calls of `dt`, each with a fresh rest pose
/// and the world `motion` gives at the call's time, and hands each call's
/// solved pose and world to `check`.
fn run(
    springs: &mut SpringBones,
    rig: &Rig,
    frames: usize,
    dt: f32,
    force: Vec3,
    motion: impl Fn(f32) -> Mat4,
    mut check: impl FnMut(usize, &Pose, Mat4),
) {
    for frame in 1..=frames {
        let world = motion(frame as f32 * dt);
        let mut pose = Pose::rest(rig);
        springs.step(rig, &mut pose, world, force, dt);
        check(frame, &pose, world);
    }
}

#[track_caller]
fn assert_direction(actual: Vec3, expected: Vec3, tolerance: f32) {
    let angle = actual.normalize().angle_between(expected.normalize());
    assert!(
        angle < tolerance,
        "{actual} points {angle} rad from {expected}"
    );
}

// Plausible defects: a tail started or held in the wrong space (the asset's
// for the world's, or the node's rest frame for its posed one), the
// stiffness term turned by the world or the node twice, or a turn written
// where no force acts.
// Oracle: the rig's geometry. With no gravity or force, every pull is along
// the animated direction, so each node keeps its rest rotation.
#[wasm_bindgen_test(unsupported = test)]
fn at_rest_without_forces_the_pose_is_unchanged() {
    // A chain that curls: each node turned about Z, each child along its
    // parent's −Y, under a turned and moved instance.
    let mut nodes = vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::from_rotation_z(0.3)),
    ];
    for index in 1..5 {
        nodes.push(node(
            Some(index),
            Vec3::new(0., -0.2, 0.05),
            Quat::from_rotation_z(0.3) * Quat::from_rotation_x(-0.2),
        ));
    }
    let rig = with_joints(nodes);
    let mut springs = SpringBones::new(
        &rig,
        &[Chain {
            tip: 0.1,
            ..chain(&rig)
        }],
        &[],
        &[],
    )
    .unwrap();
    let world = Mat4::from_rotation_translation(Quat::from_rotation_y(0.8), Vec3::new(3., 0., -2.));
    run(
        &mut springs,
        &rig,
        120,
        FRAME,
        Vec3::ZERO,
        |_| world,
        |frame, pose, _| {
            for (index, (solved, rest)) in pose.nodes.iter().zip(&rig.nodes).enumerate() {
                assert!(
                    solved.rotation.dot(rest.rest.rotation).abs() > 1. - 1e-6,
                    "frame {frame}: node {index} turned to {} from {}",
                    solved.rotation,
                    rest.rest.rotation
                );
            }
        },
    );
}

// Plausible defects: the solve writing anything but the chains' rotations
// (a translation, a scale, a morph weight, a node outside the chains), or
// a non-unit rotation, which would scale the bone.
// Oracle: the contract of `step`: it turns each chain's nodes and changes
// nothing else, so everything else is bit for bit the pose it was given.
#[wasm_bindgen_test(unsupported = test)]
fn step_writes_only_the_chains_unit_rotations() {
    let mut rig = rig(&[
        Vec3::new(0.3, -0.1, 0.),
        Vec3::new(0., -0.25, 0.1),
        Vec3::new(0.1, -0.2, -0.1),
        Vec3::new(0., -0.15, 0.),
    ]);
    // An arm beside the chain, and two morph weights.
    rig.nodes.push(node(
        Some(0),
        Vec3::new(0.4, 1.2, 0.),
        Quat::from_rotation_z(0.4),
    ));
    rig.morph_weights = vec![
        MorphWeight {
            node: 0,
            name: None,
            rest: 0.25,
        },
        MorphWeight {
            node: 0,
            name: None,
            rest: 0.75,
        },
    ];
    let chain_nodes = 1..=5;
    let mut springs = SpringBones::new(
        &rig,
        &[Chain {
            nodes: chain_nodes.clone().collect(),
            tip: 0.1,
            gravity: 1.5,
            drag: 0.1,
            ..Chain::default()
        }],
        &[],
        &[],
    )
    .unwrap();
    let bits = |v: Vec3| v.to_array().map(f32::to_bits);
    for frame in 1..=180 {
        let t = frame as f32 * FRAME;
        let world = Mat4::from_rotation_translation(
            Quat::from_rotation_y(3. * t.sin()),
            Vec3::new(2. * (4. * t).sin(), (7. * t).cos(), 0.),
        );
        // A pose that is not the rest pose: every node moved, turned and
        // scaled a little, and the weights set.
        let mut given = Pose::rest(&rig);
        for (index, node) in given.nodes.iter_mut().enumerate() {
            let wobble = (t + index as f32).sin() * 0.1;
            node.translation *= 1. + wobble;
            node.rotation = (node.rotation * Quat::from_rotation_x(wobble)).normalize();
            node.scale = Vec3::splat(1. + 0.5 * wobble);
        }
        given.morph_weights = vec![t.sin(), t.cos()];
        let mut pose = given.clone();
        springs.step(&rig, &mut pose, world, Vec3::new(0.5, 0., 2.), FRAME);
        assert_eq!(
            pose.morph_weights
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            given
                .morph_weights
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            "frame {frame}: the morph weights changed"
        );
        for (index, (solved, given)) in pose.nodes.iter().zip(&given.nodes).enumerate() {
            assert_eq!(
                bits(solved.translation),
                bits(given.translation),
                "frame {frame}: node {index}'s translation"
            );
            assert_eq!(
                bits(solved.scale),
                bits(given.scale),
                "frame {frame}: node {index}'s scale"
            );
            if chain_nodes.contains(&index) {
                assert!(
                    (solved.rotation.length() - 1.).abs() < 1e-6,
                    "frame {frame}: node {index}'s rotation {} is not a unit quaternion",
                    solved.rotation
                );
            } else {
                assert_eq!(
                    Vec4::from(solved.rotation).to_array().map(f32::to_bits),
                    Vec4::from(given.rotation).to_array().map(f32::to_bits),
                    "frame {frame}: node {index} outside the chain turned"
                );
            }
        }
    }
}

// Plausible defects: stiffness or gravity scaled by the wrong step, gravity
// taken in the model's space instead of the world's, stiffness pulling
// towards a direction other than the animated one, or a bone that never
// settles.
// Oracle: at rest the Verlet step adds `step · (s·rest + g·down)` to the
// tail and the length limit pulls it back onto the bone's sphere, so the
// tail stays put only where that sum lies along the bone: the bone settles
// along normalize(s·rest + g·down), straight down when s = 0, whatever the
// step. The instance is turned about Y, which turns `rest` and not `down`.
#[wasm_bindgen_test(unsupported = test)]
fn one_bone_settles_between_its_rest_direction_and_down() {
    let rig = rig(&[Vec3::X * 0.5]);
    let turn = Quat::from_rotation_y(0.7);
    let world = Mat4::from_rotation_translation(turn, Vec3::new(1., 2., 3.));
    for (stiffness, gravity) in [(1., 1.), (2., 0.5), (0.5, 3.), (0., 1.)] {
        let mut springs = SpringBones::new(
            &rig,
            &[Chain {
                stiffness,
                gravity,
                ..chain(&rig)
            }],
            &[],
            &[],
        )
        .unwrap();
        let mut last = Vec3::ZERO;
        run(
            &mut springs,
            &rig,
            600,
            FRAME,
            Vec3::ZERO,
            |_| world,
            |_, pose, world| {
                let at = positions(&rig, pose, world);
                last = at[2] - at[1];
            },
        );
        let expected = stiffness * (turn * Vec3::X) + gravity * Vec3::NEG_Y;
        assert_direction(last, expected, 1e-3);
    }
}

// Plausible defects: the instance's motion ignored (the chain simulated in
// the asset's space), the tail dragged along with the body, or stiffness
// that does not bring it back.
// Oracle: the rig's geometry. At rest the tip hangs straight below the
// chain's root; while the body moves along +X the tip's inertia leaves it
// behind, on the −X side, and once the body stops, stiffness and drag
// bring it back below the root.
#[wasm_bindgen_test(unsupported = test)]
fn moving_sideways_makes_the_tip_lag_and_return() {
    let rig = rig(&[Vec3::NEG_Y * 0.2; 3]);
    let mut springs = SpringBones::new(&rig, &[chain(&rig)], &[], &[]).unwrap();
    // 2 m/s along +X for half a second, then still.
    let motion = |t: f32| Mat4::from_translation(Vec3::X * 2. * t.min(0.5));
    run(
        &mut springs,
        &rig,
        300,
        FRAME,
        Vec3::ZERO,
        motion,
        |frame, pose, world| {
            let at = positions(&rig, pose, world);
            let behind = at[4].x - at[1].x;
            if (10..=30).contains(&frame) {
                assert!(
                    behind < -0.01,
                    "frame {frame}: the tip is {behind} m along the motion"
                );
            }
            if frame == 300 {
                assert!(
                    at[4].abs_diff_eq(at[1] + Vec3::NEG_Y * 0.6, 1e-3),
                    "after the stop the tip is at {}, not below the root {}",
                    at[4],
                    at[1]
                );
            }
        },
    );
}

/// A chain of three 0.1 m bones held out level along +X, which gravity
/// drops onto `collider` on the body and leaves draped over it for two
/// seconds; then the body swings along X at 1 m/s for two more, carrying
/// the collider and the chain's root. The instance scales everything by
/// `scale`. It runs at 30, 60, 90 and 144 calls a second, so the pose
/// written between two steps is tested as well as the steps'. Every call,
/// each tail of the written pose, composed through the rig in the world
/// given to that call, lies at a distance from the shape's centre or
/// segment (`distance`, in the body's space, so in the world `scale` times
/// it) of at least the two radii less 0.1 mm, f32 rounding at this scale.
/// The chain's root lies outside the grown collider and within a bone's
/// length of its surface; each tail moves under 2 cm a step, a tenth of
/// the collider's width.
fn drape_over(collider: ColliderShape, reach: f32, scale: f32, distance: impl Fn(Vec3) -> f32) {
    let rig = rig(&[Vec3::X * 0.1; 3]);
    let chain = Chain {
        stiffness: 0.,
        gravity: 1.,
        radius: 0.02,
        ..chain(&rig)
    };
    let root = distance(Vec3::Y) - reach - chain.radius;
    assert!(
        root > 0. && root < 0.1,
        "the root is {root} from the surface"
    );
    let motion = |t: f32| {
        // Still for two seconds, then 0.25 m either way and back at 1 m/s.
        let phase = (t - 2.).max(0.) % 1.;
        let x = if phase < 0.25 {
            phase
        } else if phase < 0.75 {
            0.5 - phase
        } else {
            phase - 1.
        };
        Mat4::from_translation(Vec3::new(x, 0., 4.)) * Mat4::from_scale(Vec3::splat(scale))
    };
    for rate in [30, 60, 90, 144] {
        let mut springs = SpringBones::new(
            &rig,
            std::slice::from_ref(&chain),
            &[],
            &[Collider {
                node: 0,
                shape: collider,
            }],
        )
        .unwrap();
        let mut closest = f32::INFINITY;
        run(
            &mut springs,
            &rig,
            4 * rate,
            1. / rate as f32,
            Vec3::ZERO,
            motion,
            |frame, pose, world| {
                let at = positions(&rig, pose, world);
                for (index, tail) in at[2..].iter().enumerate() {
                    let away = distance(world.inverse().transform_point3(*tail));
                    closest = closest.min(away);
                    assert!(
                        away >= reach + chain.radius - 1e-4,
                        "{rate} Hz, call {frame}: tail {index} is {away} from the collider, inside {}",
                        reach + chain.radius
                    );
                }
            },
        );
        // Unblocked, the chain would fall straight down through the
        // collider (the s = 0 case above); it must have come to lie
        // against it.
        assert!(
            closest < reach + chain.radius + 0.01,
            "{rate} Hz: no tail came within 1 cm of the collider: {closest}"
        );
    }
}

// Plausible defects: the collider not moved with its node or the instance,
// the push taken from the wrong centre, the bone's radius left out, or the
// length restore left to undo the push.
// Oracle: the sphere's geometry, its surface grown by the chain's radius.
// The sphere sits under the arc the falling chain sweeps.
#[wasm_bindgen_test(unsupported = test)]
fn tails_stay_out_of_a_sphere() {
    let center = Vec3::new(0.15, 0.85, 0.);
    drape_over(
        ColliderShape::Sphere {
            center,
            radius: 0.1,
        },
        0.1,
        1.,
        |point| point.distance(center),
    );
}

// Plausible defects: as for the sphere, and the nearest point of the
// capsule's segment taken wrongly (beyond its ends, or not moved as the
// tail moves along it).
// Oracle: the capsule's geometry: its segment, slanted across the chain's
// path so that its nearest point moves as a tail slides over it, grown by
// both radii.
#[wasm_bindgen_test(unsupported = test)]
fn tails_stay_out_of_a_capsule() {
    let (head, tail) = (Vec3::new(0., 0.88, -0.3), Vec3::new(0.3, 0.88, 0.3));
    drape_over(
        ColliderShape::Capsule {
            head,
            tail,
            radius: 0.08,
        },
        0.08,
        1.,
        |point| {
            let along = (point - head).dot(tail - head) / (tail - head).length_squared();
            point.distance(head + (tail - head) * along.clamp(0., 1.))
        },
    );
}

// Plausible defect: a capsule shorter than Godot's tolerance (a squared
// length under 1e-5, so under 3.16 mm) that lets a point past its head
// through while it pushes a point behind its head out.
// Oracle: the capsule's geometry, worked by hand. A capsule of length `L`
// along +Y from the origin, radius 0.05, and a bone of radius 0.02, so a
// reach of 0.07: a point on the axis 1 cm past the tail lands at
// `L + 0.07` on the axis, one 1 cm behind the head at −0.07, one 1 cm off
// the axis level with the segment's middle at 0.07 from it there, and one
// outside the reach stays, each within 0.01 mm (f32 rounding a metre from
// the origin). The whole picture is turned and moved, so no axis of the
// world is special; lengths either side of the old cutoff (3.1 mm under
// it, 3.2 mm over it) and 0 (a sphere) give the same pushes.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_shorter_than_godots_tolerance_pushes_from_both_ends() {
    let place = |point: Vec3| {
        Mat4::from_rotation_translation(
            Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.7, 1.1),
            Vec3::new(0.4, 1.2, -0.3),
        )
        .transform_point3(point)
    };
    for length in [0., 0.0005, 0.002, 0.0031, 0.0032] {
        let capsule = ColliderShape::Capsule {
            head: place(Vec3::ZERO),
            tail: place(Vec3::Y * length),
            radius: 0.05,
        };
        for (point, expected) in [
            (Vec3::Y * (length + 0.01), Vec3::Y * (length + 0.07)),
            (Vec3::NEG_Y * 0.01, Vec3::NEG_Y * 0.07),
            (
                Vec3::new(0.01, length / 2., 0.),
                Vec3::new(0.07, length / 2., 0.),
            ),
            (Vec3::Y * (length + 0.08), Vec3::Y * (length + 0.08)),
        ] {
            let pushed = capsule.collide(0.02, place(point));
            assert!(
                pushed.distance(place(expected)) < 1e-5,
                "a {length} m capsule moved {point} to {pushed}, not {}",
                place(expected)
            );
        }
    }
}

/// Steps a chain hanging 0.45 m below a body that moves 1 m/s along X for
/// half a second and then stands still, at `rate` calls a second, and
/// returns the tip's offset from the chain's root at 0.5 s and at 1 s.
fn tip_at_rate(rate: u32) -> [Vec3; 2] {
    let rig = rig(&[Vec3::NEG_Y * 0.15; 3]);
    let mut springs = SpringBones::new(
        &rig,
        &[Chain {
            drag: 0.1,
            ..chain(&rig)
        }],
        &[],
        &[],
    )
    .unwrap();
    let dt = 1. / rate as f32;
    let motion = |t: f32| Mat4::from_translation(Vec3::X * t.min(0.5));
    // The first call starts the chain at rest where it is given, so it is
    // made at time zero at every rate, stepping nothing.
    springs.step(&rig, &mut Pose::rest(&rig), motion(0.), Vec3::ZERO, 0.);
    let mut tips = [Vec3::ZERO; 2];
    run(
        &mut springs,
        &rig,
        rate as usize,
        dt,
        Vec3::ZERO,
        motion,
        |frame, pose, world| {
            let at = positions(&rig, pose, world);
            if frame as u32 * 2 == rate {
                tips[0] = at[4] - at[1];
            }
            if frame as u32 == rate {
                tips[1] = at[4] - at[1];
            }
        },
    );
    tips
}

// Plausible defects: steps of the call's length instead of the fixed one,
// the remainder dropped or counted twice, each step given the call's world
// rather than the world at its own time, or the output not taken between
// the last two steps.
// Oracle: an equivalence. The motion is linear between calls at every rate
// (the stop falls on a call at each), so interpolating `world` to each
// fixed step's time gives the same steps at 30, 60 and 144 calls a second;
// what is left is rounding of the carried time at the tip's speed, under
// 1 mm.
#[wasm_bindgen_test(unsupported = test)]
fn the_frame_rate_does_not_change_the_motion() {
    let at_60 = tip_at_rate(60);
    for rate in [30, 144] {
        for (time, (tip, reference)) in tip_at_rate(rate).iter().zip(&at_60).enumerate() {
            assert!(
                tip.distance(*reference) < 1e-3,
                "at {} s and {rate} calls a second the tip is at {tip}, at 60 {reference}",
                (time + 1) as f32 * 0.5
            );
        }
    }
}

// Plausible defects: `reset` that keeps the old tails, or the world of the
// call before the reset interpolated into the steps after it, either of
// which whips the chain across the kilometre.
// Oracle: the rig's geometry. Without gravity or force the settled pose is
// the rest pose, and a reset starts at rest in the pose it is given.
#[wasm_bindgen_test(unsupported = test)]
fn reset_after_a_teleport_keeps_the_settled_pose() {
    let rig = rig(&[Vec3::new(0.1, -0.15, 0.05); 3]);
    let mut springs = SpringBones::new(&rig, &[chain(&rig)], &[], &[]).unwrap();
    // A swing that settles: 0.3 m along Z, then still for 3 s.
    let here = |t: f32| Mat4::from_translation(Vec3::Z * 0.6 * t.min(0.5));
    run(
        &mut springs,
        &rig,
        210,
        FRAME,
        Vec3::ZERO,
        here,
        |_, _, _| {},
    );
    springs.reset();
    let there = Mat4::from_translation(Vec3::new(1000., 0., 0.3));
    run(
        &mut springs,
        &rig,
        60,
        FRAME,
        Vec3::ZERO,
        |_| there,
        |frame, pose, _| {
            for (index, node) in pose.nodes.iter().enumerate() {
                let angle = node.rotation.angle_between(Quat::IDENTITY);
                assert!(
                    angle < 1e-3,
                    "frame {frame}: node {index} turned {angle} rad"
                );
            }
        },
    );
}

// Plausible defects: a NaN or infinite input stored and spread to every
// later pose, a step run for a NaN or negative time, or a zero-length
// bone's direction normalised to NaN.
// Oracle: a bound: every rotation written is a finite unit quaternion, and
// a call refused for a non-finite world or force leaves the pose given.
#[wasm_bindgen_test(unsupported = test)]
fn non_finite_inputs_and_a_zero_length_bone_leave_a_finite_pose() {
    let rig = rig(&[Vec3::X * 0.2, Vec3::ZERO, Vec3::NEG_Y * 0.2]);
    let mut springs = SpringBones::new(
        &rig,
        &[Chain {
            gravity: 1.,
            tip: 0.1,
            ..chain(&rig)
        }],
        &[],
        &[Collider {
            node: 0,
            shape: ColliderShape::Sphere {
                center: Vec3::new(0.2, 0.8, 0.),
                radius: 0.05,
            },
        }],
    )
    .unwrap();
    let moved = Mat4::from_translation(Vec3::X);
    let calls = [
        (Mat4::IDENTITY, Vec3::ZERO, FRAME),
        (moved, Vec3::ZERO, f32::NAN),
        (moved, Vec3::ZERO, f32::INFINITY),
        (moved, Vec3::ZERO, -FRAME),
        (moved, Vec3::ZERO, 0.),
        (moved, Vec3::ZERO, FRAME),
        (
            Mat4::from_translation(Vec3::splat(f32::NAN)),
            Vec3::ZERO,
            FRAME,
        ),
        (
            Mat4::from_scale(Vec3::splat(f32::INFINITY)),
            Vec3::ZERO,
            FRAME,
        ),
        (Mat4::ZERO, Vec3::ZERO, FRAME),
        (moved, Vec3::splat(f32::NAN), FRAME),
        (moved, Vec3::new(f32::INFINITY, 0., 0.), FRAME),
        (moved, Vec3::splat(f32::MAX), FRAME),
        (Mat4::IDENTITY, Vec3::ZERO, 1e30),
        (moved, Vec3::ZERO, FRAME),
        (Mat4::IDENTITY, Vec3::ZERO, FRAME),
    ];
    for (call, &(world, force, dt)) in calls.iter().enumerate() {
        let given = Pose::rest(&rig);
        let mut pose = given.clone();
        springs.step(&rig, &mut pose, world, force, dt);
        for (index, node) in pose.nodes.iter().enumerate() {
            assert!(
                node.rotation.is_finite() && (node.rotation.length() - 1.).abs() < 1e-5,
                "call {call}: node {index}'s rotation is {}",
                node.rotation
            );
        }
        if !world.is_finite() || !force.is_finite() {
            assert_eq!(pose, given, "call {call} changed the pose");
        }
    }
}

// Plausible defect: a refusal missed, or reported for the wrong chain,
// collider, node or field.
// Oracle: each case breaks exactly one documented requirement of `new`.
#[wasm_bindgen_test(unsupported = test)]
fn each_refusal_names_its_cause() {
    let rig = rig(&[Vec3::X * 0.2; 2]);
    let good = chain(&rig);
    let sphere = |node, center: Vec3, radius| Collider {
        node,
        shape: ColliderShape::Sphere { center, radius },
    };
    let refused = |chains: &[Chain], colliders: &[Collider]| {
        SpringBones::new(&rig, chains, &[], colliders).err()
    };
    assert_eq!(
        refused(
            &[
                good.clone(),
                Chain {
                    nodes: vec![9],
                    ..good.clone()
                }
            ],
            &[]
        ),
        Some(SpringBonesError::ChainNode { chain: 1, node: 9 })
    );
    // Skipped intermediate node (1 -> 2 -> 3 with chain [1, 3]) is valid, and
    // claims node 2 so another chain cannot also claim it.
    assert!(
        refused(
            &[Chain {
                nodes: vec![1, 3],
                ..good.clone()
            }],
            &[]
        )
        .is_none()
    );
    assert_eq!(
        refused(
            &[
                Chain {
                    nodes: vec![1, 3],
                    ..good.clone()
                },
                Chain {
                    nodes: vec![2],
                    ..good.clone()
                },
            ],
            &[]
        ),
        Some(SpringBonesError::SharedNode {
            first: 0,
            second: 1,
            node: 2,
        })
    );
    // Non-descendant (ancestor or self) is refused.
    assert_eq!(
        refused(
            &[Chain {
                nodes: vec![2, 1],
                ..good.clone()
            }],
            &[]
        ),
        Some(SpringBonesError::NotDescendant { chain: 0, node: 1 })
    );
    assert_eq!(
        refused(
            &[Chain {
                nodes: vec![1, 1],
                ..good.clone()
            }],
            &[]
        ),
        Some(SpringBonesError::NotDescendant { chain: 0, node: 1 })
    );
    // Two chains from one fork's node: [1, 2] and [1, 3] where 2 and 3
    // are both children of 1.
    let mut fork = rig.clone();
    fork.nodes[3].parent = Some(1);
    assert_eq!(
        SpringBones::new(
            &fork,
            &[
                Chain {
                    nodes: vec![1, 2],
                    ..Chain::default()
                },
                Chain {
                    nodes: vec![1, 3],
                    ..Chain::default()
                }
            ],
            &[],
            &[]
        )
        .err(),
        Some(SpringBonesError::SharedNode {
            first: 0,
            second: 1,
            node: 1
        })
    );
    for (chain, field) in [
        (
            Chain {
                tip: f32::NAN,
                ..good.clone()
            },
            ChainField::Tip,
        ),
        (
            Chain {
                stiffness: -1.,
                ..good.clone()
            },
            ChainField::Stiffness,
        ),
        (
            Chain {
                drag: 1.5,
                ..good.clone()
            },
            ChainField::Drag,
        ),
        (
            Chain {
                drag: -0.1,
                ..good.clone()
            },
            ChainField::Drag,
        ),
        (
            Chain {
                gravity: f32::INFINITY,
                ..good.clone()
            },
            ChainField::Gravity,
        ),
        (
            Chain {
                radius: -0.01,
                ..good.clone()
            },
            ChainField::Radius,
        ),
        (
            Chain {
                max_angle: Some(-0.01),
                ..good.clone()
            },
            ChainField::MaxAngle,
        ),
        (
            Chain {
                max_angle: Some(PI + 0.01),
                ..good.clone()
            },
            ChainField::MaxAngle,
        ),
        (
            Chain {
                max_angle: Some(f32::NAN),
                ..good.clone()
            },
            ChainField::MaxAngle,
        ),
    ] {
        assert_eq!(
            refused(&[chain], &[]),
            Some(SpringBonesError::ChainValue { chain: 0, field })
        );
    }
    assert_eq!(
        refused(
            std::slice::from_ref(&good),
            &[sphere(0, Vec3::ZERO, 0.1), sphere(7, Vec3::ZERO, 0.1)]
        ),
        Some(SpringBonesError::ColliderNode {
            collider: 1,
            node: 7
        })
    );
    assert_eq!(
        refused(
            std::slice::from_ref(&good),
            &[sphere(0, Vec3::splat(f32::NAN), 0.1)]
        ),
        Some(SpringBonesError::ColliderShape { collider: 0 })
    );
    assert_eq!(
        refused(
            std::slice::from_ref(&good),
            &[Collider {
                node: 0,
                shape: ColliderShape::Capsule {
                    head: Vec3::ZERO,
                    tail: Vec3::Y,
                    radius: -0.1,
                },
            }]
        ),
        Some(SpringBonesError::ColliderShape { collider: 0 })
    );
    assert!(refused(&[good], &[sphere(0, Vec3::ZERO, 0.)]).is_none());
}

// Plausible defects: a chain that stops before a lone child, runs past a
// fork, or does not stop at a leaf.
// Oracle: the rig's hierarchy: 0 → 1 → 2, which forks into 3 and 4.
#[wasm_bindgen_test(unsupported = test)]
fn a_chain_from_a_root_runs_to_a_fork_or_a_leaf() {
    let rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
        node(Some(1), Vec3::Y, Quat::IDENTITY),
        node(Some(2), Vec3::X, Quat::IDENTITY),
        node(Some(2), Vec3::NEG_X, Quat::IDENTITY),
    ]);
    assert_eq!(Chain::from_root(&rig, 0).nodes, [0, 1, 2]);
    assert_eq!(Chain::from_root(&rig, 3).nodes, [3]);
}

/// `rig(bones)` authored `factor` times larger, in centimetres for 100,
/// under a body node scaled by `1 / factor`: the same world geometry.
fn rig_in_units(bones: &[Vec3], factor: f32) -> Rig {
    let mut rig = rig(&bones.iter().map(|bone| *bone * factor).collect::<Vec<_>>());
    rig.nodes[0].rest.scale = Vec3::splat(1. / factor);
    rig.nodes[1].rest.translation *= factor;
    rig
}

/// The world positions of the chain's nodes, frame by frame, for a chain
/// with a tip and a sphere on the body, authored `factor` times larger
/// under a `1 / factor` body, falling, draping and swung by the instance.
fn run_in_units(factor: f32) -> Vec<Vec<Vec3>> {
    let rig = rig_in_units(&[Vec3::X * 0.1; 3], factor);
    let mut springs = SpringBones::new(
        &rig,
        &[Chain {
            tip: 0.05 * factor,
            stiffness: 0.3,
            gravity: 1.,
            radius: 0.02 * factor,
            ..chain(&rig)
        }],
        &[],
        &[Collider {
            node: 0,
            shape: ColliderShape::Sphere {
                center: Vec3::new(0.15, 0.85, 0.) * factor,
                radius: 0.1 * factor,
            },
        }],
    )
    .unwrap();
    let motion = |t: f32| {
        let swing = (t - 1.).max(0.);
        Mat4::from_rotation_translation(
            Quat::from_rotation_y(0.5 * swing),
            Vec3::new(0.5 * swing.min(1.), 0., 0.),
        )
    };
    let mut frames = Vec::new();
    run(
        &mut springs,
        &rig,
        150,
        FRAME,
        Vec3::ZERO,
        motion,
        |_, pose, world| {
            frames.push(positions(&rig, pose, world)[1..].to_vec());
        },
    );
    frames
}

// Plausible defects: a bone's length, the tip, the chain's radius or a
// collider's radius taken in the world unscaled, so a rig authored in
// centimetres under a 0.01 root simulates bones a hundred times too long
// and colliders a hundred times too large or small.
// Oracle: scale invariance. Both rigs put every node, the tip and the
// sphere at the same world places, so every step's world positions must
// agree; the bound is f32 rounding (0.01 is inexact in f32, and a
// hundredfold length composed through it differs in the last bits), which
// the run's damped motion keeps near its size, far under 10 µm.
#[wasm_bindgen_test(unsupported = test)]
fn a_rig_in_centimetres_under_a_scaled_root_moves_as_one_in_metres() {
    let metres = run_in_units(1.);
    let centimetres = run_in_units(100.);
    for (frame, (a, b)) in metres.iter().zip(&centimetres).enumerate() {
        for (index, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(
                a.distance(*b) < 1e-5,
                "frame {frame}: node {} at {a} in metres, {b} in centimetres",
                index + 1
            );
        }
    }
}

// Plausible defects: the instance's scale left out of a bone's length, the
// tip or a radius, so a doubled character keeps hair and colliders of the
// old size, or the solved world direction turned back into the asset's
// space without undoing the scale.
// Oracle: scale invariance and the closed form above. Doubling the
// instance doubles every offset from it: a bone settles along
// normalize(s·rest + g·down), twice its length from its root, and tails
// stay outside colliders twice the size, by twice the chain's radius.
#[wasm_bindgen_test(unsupported = test)]
fn a_doubled_instance_doubles_lengths_and_colliders() {
    let rig = rig(&[Vec3::X * 0.5]);
    let turn = Quat::from_rotation_y(0.7);
    let world = Mat4::from_scale_rotation_translation(Vec3::splat(2.), turn, Vec3::new(1., 2., 3.));
    let mut springs = SpringBones::new(
        &rig,
        &[Chain {
            stiffness: 1.,
            gravity: 0.5,
            ..chain(&rig)
        }],
        &[],
        &[],
    )
    .unwrap();
    let mut last = Vec3::ZERO;
    run(
        &mut springs,
        &rig,
        600,
        FRAME,
        Vec3::ZERO,
        |_| world,
        |_, pose, world| {
            let at = positions(&rig, pose, world);
            last = at[2] - at[1];
        },
    );
    let expected = (turn * Vec3::X + 0.5 * Vec3::NEG_Y).normalize() * 2. * 0.5;
    assert!(
        last.abs_diff_eq(expected, 1e-3),
        "the tail settles {last} from its root, not {expected}"
    );

    let center = Vec3::new(0.15, 0.85, 0.);
    drape_over(
        ColliderShape::Sphere {
            center,
            radius: 0.1,
        },
        0.1,
        2.,
        |point| point.distance(center),
    );
    let (head, tail) = (Vec3::new(0., 0.88, -0.3), Vec3::new(0.3, 0.88, 0.3));
    drape_over(
        ColliderShape::Capsule {
            head,
            tail,
            radius: 0.08,
        },
        0.08,
        2.,
        |point| {
            let along = (point - head).dot(tail - head) / (tail - head).length_squared();
            point.distance(head + (tail - head) * along.clamp(0., 1.))
        },
    );
}

// Plausible defect: chains solved in the order given, so a chain hanging
// from another chain's node and listed first reads that node before it is
// solved and trails it by a step.
// Oracle: an equivalence. The two orders of one parent chain and one child
// chain name the same chains, so they must give the same pose.
#[wasm_bindgen_test(unsupported = test)]
fn the_order_of_chains_does_not_change_the_pose() {
    // A parent chain [1, 2] with a tip, and a child chain [3, 4, 5] hanging
    // from node 2.
    let rig = rig(&[Vec3::new(0.15, -0.1, 0.); 4]);
    let parent = Chain {
        nodes: vec![1, 2],
        tip: 0.1,
        gravity: 1.,
        ..Chain::default()
    };
    let child = Chain {
        nodes: vec![3, 4, 5],
        gravity: 1.,
        ..Chain::default()
    };
    let motion = |t: f32| {
        Mat4::from_rotation_translation(
            Quat::from_rotation_y(2. * t),
            Vec3::new((3. * t).sin(), 0., 0.),
        )
    };
    let poses = |chains: &[Chain]| {
        let mut springs = SpringBones::new(&rig, chains, &[], &[]).unwrap();
        let mut poses = Vec::new();
        run(
            &mut springs,
            &rig,
            120,
            FRAME,
            Vec3::ZERO,
            motion,
            |_, pose, _| {
                poses.push(pose.clone());
            },
        );
        poses
    };
    let given = poses(&[parent.clone(), child.clone()]);
    let reversed = poses(&[child, parent]);
    for (frame, (a, b)) in given.iter().zip(&reversed).enumerate() {
        assert_eq!(a, b, "frame {frame}: the two orders differ");
    }
}

// Plausible defect: a hitch's capped steps placing the first step at the
// call's time less seven steps, so it sees most of the frame's movement at
// once and whips the hair ahead of the character.
// Oracle: the motion's direction. Running steadily along +X, a hanging tip
// trails its root; a 0.5 s frame of the same running moves the body the
// same way, so after it the tip is still behind the root along +X.
#[wasm_bindgen_test(unsupported = test)]
fn a_hitch_does_not_whip_the_chain_ahead() {
    let rig = rig(&[Vec3::NEG_Y * 0.15; 3]);
    let mut springs = SpringBones::new(&rig, &[chain(&rig)], &[], &[]).unwrap();
    // 3 m/s along +X.
    let motion = |t: f32| Mat4::from_translation(Vec3::X * 3. * t);
    let mut behind = 0.;
    run(
        &mut springs,
        &rig,
        120,
        FRAME,
        Vec3::ZERO,
        motion,
        |_, pose, world| {
            let at = positions(&rig, pose, world);
            behind = at[4].x - at[1].x;
        },
    );
    assert!(
        behind < 0.,
        "running, the tip is {behind} m along the motion"
    );
    let world = motion(2.5);
    let mut pose = Pose::rest(&rig);
    springs.step(&rig, &mut pose, world, Vec3::ZERO, 0.5);
    let at = positions(&rig, &pose, world);
    let behind = at[4].x - at[1].x;
    assert!(
        behind < 0.,
        "after the hitch the tip is {behind} m along the motion"
    );
}

/// The length of every bone of `hanging`'s chains, their tips included.
const BONE: f32 = 0.08;
/// `hanging`'s leg: a node on the body at its origin, which a test moves
/// through the pose to carry a sphere.
const LEG: usize = 1;
/// The chains' radius, `Chain`'s default.
const RADIUS: f32 = 0.02;

/// A body (node 0) with a leg (node 1) and a hip (node 2) at its origin,
/// and a chain from each of `roots` of `nodes` nodes, each `bone` from the
/// one before, and a tip `BONE` on along it, so as many bones as nodes.
/// Odd chains hang from the hip, so they are solved after the even ones
/// whatever order they are given in. No node is rotated.
fn hanging(roots: &[Vec3], nodes: &[usize], bone: Vec3) -> (Rig, Vec<Chain>) {
    let mut rig = vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::ZERO, Quat::IDENTITY),
    ];
    let mut chains = Vec::new();
    for (index, (&root, &count)) in roots.iter().zip(nodes).enumerate() {
        let first = rig.len();
        let parent = if index % 2 == 0 { 0 } else { 2 };
        rig.push(node(Some(parent), root, Quat::IDENTITY));
        for _ in 1..count {
            rig.push(node(Some(rig.len() - 1), bone, Quat::IDENTITY));
        }
        chains.push(Chain {
            nodes: (first..first + count).collect(),
            tip: BONE,
            gravity: 0.5,
            ..Chain::default()
        });
    }
    (with_joints(rig), chains)
}

/// `count` roots evenly round a circle of `radius` about the body's Y axis
/// at 1 m, the first on +X, turning towards +Z.
fn ring(count: usize, radius: f32) -> Vec<Vec3> {
    (0..count)
        .map(|index| {
            let angle = index as f32 / count as f32 * std::f32::consts::TAU;
            Vec3::new(angle.cos() * radius, 1., angle.sin() * radius)
        })
        .collect()
}

/// A sphere of `radius` on the leg.
fn leg(radius: f32) -> Collider {
    Collider {
        node: LEG,
        shape: ColliderShape::Sphere {
            center: Vec3::ZERO,
            radius,
        },
    }
}

/// Each chain's tails in the world as `pose` draws them: its nodes after
/// the first, then its tip, `tip` on from the last node the way it lies
/// from its parent at rest.
fn drawn_tails(rig: &Rig, pose: &Pose, world: Mat4, chains: &[Chain]) -> Vec<Vec<Vec3>> {
    let mut locals = Vec::new();
    let mut joints = JointMatrices::new();
    pose.local_matrices(&mut locals);
    rig.joint_matrices(&locals, &mut joints).unwrap();
    let globals = joints.matrices();
    chains
        .iter()
        .map(|chain| {
            let last = *chain.nodes.last().unwrap();
            let tip = rig.nodes[last].rest.translation.normalize() * chain.tip;
            chain.nodes[1..]
                .iter()
                .map(|&node| globals[node].w_axis.truncate())
                .chain([globals[last].transform_point3(tip)])
                .map(|point| world.transform_point3(point))
                .collect()
        })
        .collect()
}

/// Steps `springs` at `rate` calls a second for `seconds`, each call with
/// the rest pose but the leg at `leg(t)` in the body's space and the
/// instance at `world(t)`, and hands each call's drawn tails, world and
/// leg, and the solver, to `check`.
#[allow(clippy::too_many_arguments)]
fn kick(
    springs: &mut SpringBones,
    rig: &Rig,
    chains: &[Chain],
    rate: u32,
    seconds: f32,
    leg: impl Fn(f32) -> Vec3,
    world: impl Fn(f32) -> Mat4,
    mut check: impl FnMut(usize, &[Vec<Vec3>], Mat4, Vec3, &SpringBones),
) {
    let dt = 1. / rate as f32;
    for frame in 1..=(seconds * rate as f32).round() as usize {
        let t = frame as f32 * dt;
        let (world, leg) = (world(t), leg(t));
        let mut pose = Pose::rest(rig);
        pose.nodes[LEG].translation = leg;
        springs.step(rig, &mut pose, world, Vec3::ZERO, dt);
        let tails = drawn_tails(rig, &pose, world, chains);
        check(frame, &tails, world, leg, springs);
    }
}

/// How far the distance between chain `a`'s and chain `b`'s tails at each
/// depth both reach strays from its length in `rest`, the most, as a
/// fraction of that length.
fn stray(rest: &[Vec<Vec3>], tails: &[Vec<Vec3>], [a, b]: [usize; 2]) -> f32 {
    rest[a]
        .iter()
        .zip(&rest[b])
        .zip(tails[a].iter().zip(&tails[b]))
        .map(|((rest_a, rest_b), (a, b))| {
            let rest = rest_a.distance(*rest_b);
            (a.distance(*b) - rest).abs() / rest
        })
        .fold(0., f32::max)
}

/// The leg's path: from `from` to `to` in the body's space over a second,
/// then still.
fn stride(from: Vec3, to: Vec3) -> impl Fn(f32) -> Vec3 {
    move |t| from.lerp(to, t.min(1.))
}

/// A turned and moved instance, still for 1.5 s, then swung 0.25 m either
/// way along the body's X and back at 1 m/s.
fn swing(t: f32) -> Mat4 {
    let phase = (t - 1.5).max(0.) % 1.;
    let x = if phase < 0.25 {
        phase
    } else if phase < 0.75 {
        0.5 - phase
    } else {
        phase - 1.
    };
    Mat4::from_rotation_translation(Quat::from_rotation_y(0.5), Vec3::new(1., 0., 2.))
        * Mat4::from_translation(Vec3::X * x)
}

/// Chains from `roots`, `nodes` long, held out level along +Z, which
/// gravity drops (stiffness 0, gravity 1) onto a sphere 0.07 in radius on
/// the leg at `center` (in reach of the roots, as a body part under them),
/// left to drape for 1.5 s and swung along X for 2 s more, at `rate` calls
/// a second with `sheets`; each call's drawn tails go to `check`, with
/// their rest places.
fn dropped(
    roots: &[Vec3],
    nodes: &[usize],
    sheets: &[Sheet],
    center: Vec3,
    rate: u32,
    mut check: impl FnMut(&[Vec<Vec3>], &[Vec<Vec3>]),
) {
    let (rig, chains) = hanging(roots, nodes, Vec3::Z * BONE);
    let chains: Vec<Chain> = chains
        .into_iter()
        .map(|chain| Chain {
            stiffness: 0.,
            gravity: 1.,
            ..chain
        })
        .collect();
    let mut springs = SpringBones::new(&rig, &chains, sheets, &[leg(0.07)]).unwrap();
    let rest = drawn_tails(&rig, &Pose::rest(&rig), swing(0.), &chains);
    kick(
        &mut springs,
        &rig,
        &chains,
        rate,
        3.5,
        |_| center,
        swing,
        |_, tails, _, _, _| check(&rest, tails),
    );
}

/// The most chain pair `pair`'s spacing strays as they are `dropped`.
fn dropped_stray(
    roots: &[Vec3],
    nodes: &[usize],
    sheets: &[Sheet],
    center: Vec3,
    rate: u32,
    pair: [usize; 2],
) -> f32 {
    let mut most = 0f32;
    dropped(roots, nodes, sheets, center, rate, |rest, tails| {
        most = most.max(stray(rest, tails, pair));
    });
    most
}

/// Under `dropped`'s chains: a sphere between two chains 0.1 m apart along
/// X, below their third tails, wider than their gap.
const BETWEEN: Vec3 = Vec3::new(0., 0.88, 0.16);

// Plausible defects: links that do nothing, link the wrong bones, or are
// undone by the chains' restore.
// Oracle: the rig's rest geometry. Two chains 0.1 m apart fall onto a
// sphere between them, wider than their gap, and are swung across it.
// Apart, each slides off its side of the sphere; as a sheet, their
// same-depth tails keep within 10% of their 0.1 m spacing as the pair
// drapes over it, at 30, 60, 90 and 144 calls a second.
#[wasm_bindgen_test(unsupported = test)]
fn a_sheet_keeps_its_spacing_where_a_collider_parts_separate_chains() {
    let roots = [Vec3::new(-0.05, 1., 0.), Vec3::new(0.05, 1., 0.)];
    let apart = dropped_stray(&roots, &[4; 2], &[], BETWEEN, 60, [0, 1]);
    assert!(
        apart > 0.1,
        "apart, the chains' spacing strays only {apart} of its length"
    );
    let sheet = Sheet {
        chains: vec![0, 1],
        closed: false,
        ..Sheet::default()
    };
    for rate in [30, 60, 90, 144] {
        let linked = dropped_stray(
            &roots,
            &[4; 2],
            std::slice::from_ref(&sheet),
            BETWEEN,
            rate,
            [0, 1],
        );
        assert!(
            linked < 0.1,
            "{rate} Hz: as a sheet, the chains' spacing strays {linked} of its length"
        );
    }
}

// Plausible defect: `closed` ignored, or linking the wrong ends.
// Oracle: the rig's rest geometry. A skirt of six chains round a torso
// capsule, each 0.15 m from its neighbours, swung along X by the body.
// Open, the last and the first are the sheet's free edges and swing apart;
// closed, they are linked and keep within 10% of their spacing. The torso
// clears the links by the chains' radius at rest, as an asset's must: six
// chains 0.15 m from the axis put each link's middle 0.15 cos 30° = 0.130 m
// from it, so the torso's 0.10 m and the chains' 0.02 m leave it clear.
#[wasm_bindgen_test(unsupported = test)]
fn a_closed_sheet_links_its_last_chain_to_its_first() {
    let (rig, chains) = hanging(&ring(6, 0.15), &[5; 6], Vec3::NEG_Y * BONE);
    let torso = Collider {
        node: 0,
        shape: ColliderShape::Capsule {
            head: Vec3::Y * 0.4,
            tail: Vec3::Y * 1.1,
            radius: 0.10,
        },
    };
    let gap = |closed| {
        let sheet = Sheet {
            chains: (0..6).collect(),
            closed,
            ..Sheet::default()
        };
        let mut springs = SpringBones::new(&rig, &chains, &[sheet], &[torso]).unwrap();
        let rest = drawn_tails(&rig, &Pose::rest(&rig), swing(0.), &chains);
        let mut most = 0f32;
        kick(
            &mut springs,
            &rig,
            &chains,
            60,
            3.5,
            |_| Vec3::ZERO,
            swing,
            |_, tails, _, _, _| most = most.max(stray(&rest, tails, [5, 0])),
        );
        most
    };
    let (open, closed) = (gap(false), gap(true));
    assert!(
        open > 0.1,
        "open, the last and first chains' spacing strays only {open} of its length"
    );
    assert!(
        closed < 0.1,
        "closed, the last and first chains' spacing strays {closed} of its length"
    );
}

// Plausible defects: links run past the shorter chain's last bone (into
// another chain's bones, or out of range), or stop short of it.
// Oracle: the rig's rest geometry, and an equivalence. A chain of three
// bones beside one of six as a sheet (given second-first, and solved
// first: the short chain is followed in the solve by a third, lone chain
// well away) fall onto a sphere under the short chain's tails. Those keep
// within 10% of their spacing, and the lone chain moves bit for bit as it
// does with no sheet at all.
#[wasm_bindgen_test(unsupported = test)]
fn chains_of_unequal_length_link_down_to_the_shorter() {
    let roots = [
        Vec3::new(0.05, 1., 0.),
        Vec3::new(-0.05, 1., 0.),
        Vec3::new(0.6, 1., 0.),
    ];
    let run = |sheets: &[Sheet]| {
        let (mut most, mut lone) = (0f32, Vec::new());
        dropped(&roots, &[3, 6, 4], sheets, BETWEEN, 60, |rest, tails| {
            most = most.max(stray(rest, tails, [1, 0]));
            lone.push(tails[2].clone());
        });
        (most, lone)
    };
    let (_, alone) = run(&[]);
    let (most, beside) = run(&[Sheet {
        chains: vec![1, 0],
        closed: false,
        ..Sheet::default()
    }]);
    assert!(
        most < 0.1,
        "the linked depths' spacing strays {most} of its length"
    );
    assert_eq!(beside, alone, "a chain in no sheet moved with the sheet");
}

// Plausible defects: a link's length taken from the rig's rest pose rather
// than the pose given, or in the asset's units rather than the world's, so
// links pull a still sheet out of its pose.
// Oracle: the pose given. Without gravity or force, a sheet whose pose
// spreads its roots 1.3 times wider than the rig's rest and tilts every
// bone, under a turned, moved and 1.5 times scaled instance, keeps that
// pose's rotations.
#[wasm_bindgen_test(unsupported = test)]
fn at_rest_a_sheet_keeps_the_pose_given() {
    let (rig, chains) = hanging(&ring(4, 0.12), &[4; 4], Vec3::NEG_Y * BONE);
    let chains: Vec<Chain> = chains
        .into_iter()
        .map(|chain| Chain {
            gravity: 0.,
            ..chain
        })
        .collect();
    let mut springs = SpringBones::new(
        &rig,
        &chains,
        &[Sheet {
            chains: (0..4).collect(),
            closed: true,
            ..Sheet::default()
        }],
        &[],
    )
    .unwrap();
    let mut given = Pose::rest(&rig);
    for chain in &chains {
        given.nodes[chain.nodes[0]].translation *= Vec3::new(1.3, 1., 1.3);
        for &node in &chain.nodes {
            given.nodes[node].rotation = Quat::from_rotation_x(0.3);
        }
    }
    let world = Mat4::from_scale_rotation_translation(
        Vec3::splat(1.5),
        Quat::from_rotation_y(0.8),
        Vec3::new(3., 0., -2.),
    );
    for frame in 1..=120 {
        let mut pose = given.clone();
        springs.step(&rig, &mut pose, world, Vec3::ZERO, FRAME);
        for (index, (solved, given)) in pose.nodes.iter().zip(&given.nodes).enumerate() {
            assert!(
                solved.rotation.dot(given.rotation).abs() > 1. - 1e-6,
                "frame {frame}: node {index} turned to {} from {}",
                solved.rotation,
                given.rotation
            );
        }
    }
}

// Plausible defects: tails the links moved left off their bones' lengths,
// or a chain hanging from a sheet's chain left on its parent's tail before
// the links moved it.
// Oracle: the rig's rest geometry. Through a kick of a closed skirt under
// an instance scaled by 1.5, every solved tail lies 1.5 · `BONE` from its
// bone's head, within 0.1 mm (f32 rounding at this scale, as the collider
// tests allow): the chain's root, placed by the instance, or the tail
// before it; a tassel hangs from a skirt chain's second node at its third
// node's place, so its head is the second bone's tail.
#[wasm_bindgen_test(unsupported = test)]
fn bones_keep_their_lengths_in_a_sheet() {
    let (mut rig, mut chains) = hanging(&ring(6, 0.12), &[5; 6], Vec3::NEG_Y * BONE);
    let tassel = rig.nodes.len();
    for index in 0..3 {
        let parent = if index == 0 {
            chains[0].nodes[1]
        } else {
            tassel + index - 1
        };
        rig.nodes
            .push(node(Some(parent), Vec3::NEG_Y * BONE, Quat::IDENTITY));
        rig.joints.push(Joint {
            node: tassel + index,
            inverse_bind: Mat4::IDENTITY,
        });
    }
    chains.push(Chain {
        nodes: (tassel..tassel + 3).collect(),
        ..chains[0].clone()
    });
    let mut springs = SpringBones::new(
        &rig,
        &chains,
        &[Sheet {
            chains: (0..6).collect(),
            closed: true,
            ..Sheet::default()
        }],
        &[leg(0.07)],
    )
    .unwrap();
    let world = |_| {
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.5),
            Quat::from_rotation_y(0.5),
            Vec3::new(1., 0., 2.),
        )
    };
    let between = Quat::from_rotation_y(30f32.to_radians()) * Vec3::X;
    kick(
        &mut springs,
        &rig,
        &chains,
        60,
        1.5,
        stride(Vec3::Y * 0.75, Vec3::Y * 0.75 + between * 0.35),
        world,
        |frame, _, world, _, springs| {
            let tail = |node: usize| {
                springs
                    .bones
                    .iter()
                    .find(|bone| bone.node == node)
                    .unwrap()
                    .tail
            };
            for (index, chain) in chains.iter().enumerate() {
                let mut head = if index == 6 {
                    tail(chains[0].nodes[1])
                } else {
                    world.transform_point3(rig.nodes[chain.nodes[0]].rest.translation)
                };
                for &node in &chain.nodes {
                    let length = tail(node).distance(head);
                    assert!(
                        (length - 1.5 * BONE).abs() < 1e-4,
                        "frame {frame}: chain {index}'s bone at node {node} is {length} long"
                    );
                    head = tail(node);
                }
            }
        },
    );
}

// Plausible defects: the links' moves not taken back through the collider
// pass, or the written pose between two steps leaving it.
// Oracle: the colliders' geometry. A closed skirt round a torso capsule,
// kicked by the leg's sphere and then swung along X by the body, at 30, 60,
// 90 and 144 calls a second: every tail drawn stays at least the two radii
// less 0.1 mm from each collider's centre or segment, and the sphere,
// grown by the chains' radius, comes within 1 mm of the sheet (a tail, or
// a link between two chains' tails at one depth, which hold it off
// between them), so the scenario presses it on the sheet. At 60 calls a second each call runs one step in its own world, so
// the solver's tails, which the pose written covers for, are held to the
// same bound there.
#[wasm_bindgen_test(unsupported = test)]
fn a_sheet_stays_out_of_colliders() {
    let (rig, chains) = hanging(&ring(6, 0.12), &[5; 6], Vec3::NEG_Y * BONE);
    let sheet = Sheet {
        chains: (0..6).collect(),
        closed: true,
        ..Sheet::default()
    };
    let (bottom, top) = (Vec3::Y * 0.5, Vec3::Y * 1.1);
    let torso = Collider {
        node: 0,
        shape: ColliderShape::Capsule {
            head: bottom,
            tail: top,
            radius: 0.06,
        },
    };
    let between = Quat::from_rotation_y(30f32.to_radians()) * Vec3::X;
    for rate in [30, 60, 90, 144] {
        let mut springs = SpringBones::new(
            &rig,
            &chains,
            std::slice::from_ref(&sheet),
            &[leg(0.07), torso],
        )
        .unwrap();
        let mut closest = f32::INFINITY;
        kick(
            &mut springs,
            &rig,
            &chains,
            rate,
            3.5,
            stride(Vec3::Y * 0.75, Vec3::Y * 0.75 + between * 0.35),
            swing,
            |frame, tails, world, leg, springs| {
                let inverse = world.inverse();
                for (index, chain) in tails.iter().enumerate() {
                    let next = &tails[(index + 1) % tails.len()];
                    for (&a, &b) in chain.iter().zip(next) {
                        let [a, b] = [a, b].map(|point| inverse.transform_point3(point));
                        let along = ((leg - a).dot(b - a) / (b - a).length_squared()).clamp(0., 1.);
                        closest = closest.min(leg.distance(a + (b - a) * along) - 0.07 - RADIUS);
                    }
                }
                let solved = springs.bones.iter().map(|bone| bone.tail);
                let solved = solved.filter(|_| rate == 60);
                for tail in tails.iter().flatten().copied().chain(solved) {
                    let local = world.inverse().transform_point3(tail);
                    let along = ((local - bottom).dot(top - bottom)
                        / (top - bottom).length_squared())
                    .clamp(0., 1.);
                    for (name, away, reach) in [
                        ("leg", local.distance(leg), 0.07),
                        (
                            "torso",
                            local.distance(bottom + (top - bottom) * along),
                            0.06,
                        ),
                    ] {
                        if name == "leg" {
                            closest = closest.min(away - reach - RADIUS);
                        }
                        assert!(
                            away >= reach + RADIUS - 1e-4,
                            "{rate} Hz, call {frame}: a tail is {away} from the {name}'s collider"
                        );
                    }
                }
            },
        );
        assert!(
            closest < 1e-3,
            "{rate} Hz: the sheet came no nearer than {closest} to the leg"
        );
    }
}

// Plausible defect: a sheet refusal missed, or reported for the wrong
// sheet or chain.
// Oracle: each case breaks exactly one documented requirement of `new`.
#[wasm_bindgen_test(unsupported = test)]
fn each_sheet_refusal_names_its_cause() {
    let (rig, chains) = hanging(&ring(3, 0.12), &[3; 3], Vec3::NEG_Y * BONE);
    let sheet = |chains: &[usize]| Sheet {
        chains: chains.to_vec(),
        closed: false,
        ..Sheet::default()
    };
    let refused = |sheets: &[Sheet]| SpringBones::new(&rig, &chains, sheets, &[]).err();
    assert_eq!(
        refused(&[sheet(&[0, 1]), sheet(&[2, 5])]),
        Some(SpringBonesError::SheetChain { sheet: 1, chain: 5 })
    );
    assert_eq!(
        refused(&[sheet(&[0, 1]), sheet(&[2, 1])]),
        Some(SpringBonesError::SharedChain {
            first: 0,
            second: 1,
            chain: 1
        })
    );
    assert_eq!(
        refused(&[sheet(&[0, 1, 0])]),
        Some(SpringBonesError::SharedChain {
            first: 0,
            second: 0,
            chain: 0
        })
    );
    assert!(refused(&[sheet(&[2, 0, 1])]).is_none());
}

// Plausible defects: links across the grid's cells, or anything else that
// keeps a sheet from shearing, so a skirt cannot swing the way the body
// moves or the wind blows.
// Oracle: the closed form of `one_bone_settles_between_its_rest_direction_and_down`
// at s = 0, with a level force added to gravity: every bone settles along
// normalize(g·down + force). Six parallel chains hanging in a ring, tied as
// a closed sheet, all turning the same way, keep every link between tails
// at one depth at its length, so the sheet must settle as its chains do.
#[wasm_bindgen_test(unsupported = test)]
fn a_closed_sheet_shears_as_its_chains_swing() {
    let (rig, chains) = hanging(&ring(6, 0.12), &[5; 6], Vec3::NEG_Y * BONE);
    let chains: Vec<Chain> = chains
        .into_iter()
        .map(|chain| Chain {
            stiffness: 0.,
            gravity: 1.,
            ..chain
        })
        .collect();
    let mut springs = SpringBones::new(
        &rig,
        &chains,
        &[Sheet {
            chains: (0..6).collect(),
            closed: true,
            ..Sheet::default()
        }],
        &[],
    )
    .unwrap();
    let world = Mat4::from_rotation_translation(Quat::from_rotation_y(0.7), Vec3::new(1., 2., 3.));
    let force = Vec3::new(0.6, 0., -0.3);
    let mut last = Pose::rest(&rig);
    run(
        &mut springs,
        &rig,
        600,
        FRAME,
        force,
        |_| world,
        |_, pose, _| last = pose.clone(),
    );
    let at = positions(&rig, &last, world);
    let tails = drawn_tails(&rig, &last, world, &chains);
    let expected = force + Vec3::NEG_Y;
    for (index, chain) in chains.iter().enumerate() {
        let mut head = at[chain.nodes[0]];
        for &tail in &tails[index] {
            assert_direction(tail - head, expected, 1e-3);
            head = tail;
        }
    }
}

/// Two chains 0.1 m apart tied as a sheet, one losing a tenth of its
/// motion a step and the other six tenths, so apart they swing apart, on a
/// body that moves 1 m/s along X and grows from 1 to 2 times its size
/// over half a second, then holds, at `rate` calls a second. Returns both
/// chains' tails at 0.5 s and at 1 s.
fn sheet_at_rate(rate: u32) -> [Vec<Vec<Vec3>>; 2] {
    let (rig, chains) = hanging(
        &[Vec3::new(-0.05, 1., 0.), Vec3::new(0.05, 1., 0.)],
        &[4; 2],
        Vec3::NEG_Y * BONE,
    );
    let chains = [
        Chain {
            drag: 0.1,
            ..chains[0].clone()
        },
        Chain {
            drag: 0.6,
            ..chains[1].clone()
        },
    ];
    let mut springs = SpringBones::new(
        &rig,
        &chains,
        &[Sheet {
            chains: vec![0, 1],
            closed: false,
            ..Sheet::default()
        }],
        &[],
    )
    .unwrap();
    let motion = |t: f32| {
        let t = t.min(0.5);
        Mat4::from_translation(Vec3::X * t) * Mat4::from_scale(Vec3::splat(1. + 2. * t))
    };
    springs.step(&rig, &mut Pose::rest(&rig), motion(0.), Vec3::ZERO, 0.);
    let mut tails = [Vec::new(), Vec::new()];
    run(
        &mut springs,
        &rig,
        rate as usize,
        1. / rate as f32,
        Vec3::ZERO,
        motion,
        |frame, pose, world| {
            if frame as u32 * 2 == rate {
                tails[0] = drawn_tails(&rig, pose, world, &chains);
            }
            if frame as u32 == rate {
                tails[1] = drawn_tails(&rig, pose, world, &chains);
            }
        },
    );
    tails
}

// Plausible defects: a link's length taken from the call's world rather
// than each fixed step's, or a length the sheet's rounds hold from another
// step, so a sheet on a growing body moves differently at another rate.
// Oracle: the equivalence of `the_frame_rate_does_not_change_the_motion`:
// the motion is linear between calls at every rate, so the steps are the
// same at 30, 60 and 144 calls a second, to rounding under 1 mm.
#[wasm_bindgen_test(unsupported = test)]
fn the_frame_rate_does_not_change_a_sheet() {
    let at_60 = sheet_at_rate(60);
    for rate in [30, 144] {
        for (time, (tails, reference)) in sheet_at_rate(rate).iter().zip(&at_60).enumerate() {
            for (tail, expected) in tails.iter().flatten().zip(reference.iter().flatten()) {
                assert!(
                    tail.distance(*expected) < 1e-3,
                    "at {} s and {rate} calls a second a tail is at {tail}, at 60 {expected}",
                    (time + 1) as f32 * 0.5
                );
            }
        }
    }
}

/// Two chains 0.1 m apart tied as a sheet, hanging, with a sphere 0.02 m
/// in radius just behind the middle of their second link (0.04 m with the
/// chains' radius, so it misses both tails and presses the link 2 cm
/// forward), settled for ten seconds under a turned, moved instance scaled
/// by `scale`, with stiffness and gravity, which are in world units, scaled
/// with it. Returns the tails' offsets from the instance's origin.
fn pressed(scale: f32) -> Vec<Vec3> {
    let (rig, chains) = hanging(
        &[Vec3::new(-0.05, 1., 0.), Vec3::new(0.05, 1., 0.)],
        &[4; 2],
        Vec3::NEG_Y * BONE,
    );
    let chains: Vec<Chain> = chains
        .into_iter()
        .map(|chain| Chain {
            stiffness: chain.stiffness * scale,
            gravity: chain.gravity * scale,
            ..chain
        })
        .collect();
    let sphere = Collider {
        node: 0,
        shape: ColliderShape::Sphere {
            center: Vec3::new(0., 1. - 2. * BONE, -0.02),
            radius: 0.02,
        },
    };
    let mut springs = SpringBones::new(
        &rig,
        &chains,
        &[Sheet {
            chains: vec![0, 1],
            closed: false,
            ..Sheet::default()
        }],
        &[sphere],
    )
    .unwrap();
    let origin = Vec3::new(1., 2., 3.);
    let world = Mat4::from_scale_rotation_translation(
        Vec3::splat(scale),
        Quat::from_rotation_y(0.7),
        origin,
    );
    let mut last = Pose::rest(&rig);
    run(
        &mut springs,
        &rig,
        600,
        FRAME,
        Vec3::ZERO,
        |_| world,
        |_, pose, _| last = pose.clone(),
    );
    drawn_tails(&rig, &last, world, &chains)
        .into_iter()
        .flatten()
        .map(|tail| tail - origin)
        .collect()
}

// Plausible defects: a link's collision radius, or its length, not scaled
// with the instance, so a doubled character's sheet sits closer to its
// colliders or spaced differently than the same character's.
// Oracle: scale invariance, as `a_doubled_instance_doubles_lengths_and_colliders`:
// with every length doubled, the sphere's included, and the world-unit
// stiffness and gravity doubled too, each step is the single instance's
// doubled, so the pressed sheet settles with every tail's offset from the
// instance twice the single one's, within that test's 1 mm.
#[wasm_bindgen_test(unsupported = test)]
fn a_doubled_instance_doubles_a_pressed_sheet() {
    let (single, doubled) = (pressed(1.), pressed(2.));
    for (single, doubled) in single.iter().zip(&doubled) {
        assert!(
            doubled.abs_diff_eq(*single * 2., 1e-3),
            "a tail settles {doubled} from the doubled instance, not {}",
            *single * 2.
        );
    }
}

/// A closed skirt of eight chains round a 0.15 m ring, five bones each,
/// and a collider on the leg driven from the body's axis at 0.75 m out
/// between the first two chains by 0.35 m over a second, then held for
/// one, at `rate` calls a second, under an instance scaled by `scale`
/// with the chains' world-unit stiffness and gravity scaled alike, so
/// every scale runs the same motion at its own size. Returns the most the
/// first two chains' tails at any depth spread past their rest spacing, as
/// a fraction of it.
fn wedged(shape: ColliderShape, rate: u32, scale: f32) -> f32 {
    let (rig, chains) = hanging(&ring(8, 0.15), &[5; 8], Vec3::NEG_Y * BONE);
    let chains: Vec<Chain> = chains
        .into_iter()
        .map(|chain| Chain {
            stiffness: chain.stiffness * scale,
            gravity: chain.gravity * scale,
            ..chain
        })
        .collect();
    let world = Mat4::from_scale(Vec3::splat(scale));
    let mut springs = SpringBones::new(
        &rig,
        &chains,
        &[Sheet {
            chains: (0..8).collect(),
            closed: true,
            ..Sheet::default()
        }],
        &[Collider { node: LEG, shape }],
    )
    .unwrap();
    let rest = drawn_tails(&rig, &Pose::rest(&rig), world, &chains);
    let between = Quat::from_rotation_y(-22.5f32.to_radians()) * Vec3::X;
    let mut most = 0f32;
    kick(
        &mut springs,
        &rig,
        &chains,
        rate,
        2.,
        stride(Vec3::Y * 0.75, Vec3::Y * 0.75 + between * 0.35),
        |_| world,
        |_, tails, _, _, _| {
            for (depth, (a, b)) in tails[0].iter().zip(&tails[1]).enumerate() {
                let gap = rest[0][depth].distance(rest[1][depth]);
                most = most.max((a.distance(*b) - gap) / gap);
            }
        },
    );
    most
}

// Plausible defects: links that do not collide, or are pushed the wrong
// way, so a leg wider than the gap between two chains of a skirt wedges
// them apart and goes between them (measured with link collision
// disabled: their link stretches 54% to 55% at these rates).
// Oracle: the skirt's rest geometry. Eight chains round a 0.15 m ring are
// 0.115 m apart; a sphere 0.07 m in radius, 0.18 m wide with the chains'
// radius, can pass between two of them only by stretching their link 57%.
// Driven out from inside the skirt between them, it leaves that link at
// every depth no more than 10% longer than its length. (Pressed outward,
// the link is also briefly shortened, by up to 12%; shortening does not let
// a collider through.)
#[wasm_bindgen_test(unsupported = test)]
fn a_sphere_wider_than_the_gap_cannot_part_two_chains() {
    for rate in [30, 60, 90, 144] {
        let most = wedged(
            ColliderShape::Sphere {
                center: Vec3::ZERO,
                radius: 0.07,
            },
            rate,
            1.,
        );
        assert!(
            most < 0.1,
            "{rate} Hz: the two chains' spacing spreads {most} past its length"
        );
    }
}

// Plausible defects: as for the sphere, and the nearest points of a link
// and the capsule's segment taken wrongly (measured with link collision
// disabled: the link stretches 55% to 57% at these rates), or by a test
// that holds at one size only (a fixed threshold for parallel segments
// takes every short link as parallel to the capsule: 23% at a quarter
// size).
// Oracle: as for the sphere. An upright capsule 0.07 m in radius across
// the skirt's lower rows, a leg, driven out between two chains, leaves
// their link at every depth no more than 10% longer than its length, for
// the character at its own size and at a quarter of it.
#[wasm_bindgen_test(unsupported = test)]
fn a_capsule_wider_than_the_gap_cannot_part_two_chains() {
    for (rate, scale) in [(30, 1.), (60, 1.), (90, 1.), (144, 1.), (60, 0.25)] {
        let most = wedged(
            ColliderShape::Capsule {
                head: Vec3::Y * 0.1,
                tail: Vec3::NEG_Y * 0.1,
                radius: 0.07,
            },
            rate,
            scale,
        );
        assert!(
            most < 0.1,
            "{rate} Hz, scale {scale}: the two chains' spacing spreads {most} past its length"
        );
    }
}

// A previous quarter-turn must not override either an aligned or an
// opposite target. Only zero-length inputs lack a direction to solve.
#[wasm_bindgen_test(unsupported = test)]
fn from_to_rotation_turns_aligned_bones_by_nothing() {
    let previous = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let from = Vec3::new(0.3, -0.8, 0.52).normalize();
    let nudged = Quat::from_axis_angle(from.any_orthonormal_vector(), 1e-6) * from;
    for to in [from, nudged] {
        let turn = super::from_to_rotation(from, to, previous);
        assert!(
            turn.angle_between(Quat::IDENTITY) < 1e-5 && (turn * from).distance(to) < 2e-6,
            "{from} to {to} turned by {turn}"
        );
    }
    for to in [
        -from,
        (-from + from.any_orthonormal_vector() * 0.001).normalize(),
    ] {
        assert!((super::from_to_rotation(from, to, previous) * from).distance(to) < 2e-6);
    }
    for (from, to) in [
        (Vec3::ZERO, from),
        (from, Vec3::ZERO),
        (Vec3::ZERO, Vec3::ZERO),
    ] {
        assert_eq!(
            super::from_to_rotation(from, to, previous),
            previous,
            "{from} to {to}"
        );
    }
    let to = Vec3::new(-0.6, 0., 0.8);
    assert!((super::from_to_rotation(from, to, previous) * from).distance(to) < 1e-6);
}

// Plausible defects: per-spring collider-group filtering ignored (all colliders
// hit every spring), empty colliderGroups still colliding, coincident capsule
// endpoints dividing by zero, or sheet links colliding against the union rather
// than the intersection of their two endpoint chains' collider sets.
#[wasm_bindgen_test(unsupported = test)]
fn per_spring_collider_groups_coincident_capsule_and_sheet_intersection() {
    // Three parallel vertical chains (left, mid, right) hanging down -Y from y=1:
    //   chain 0: x = -0.1 (collider group 0 -> collider 0)
    //   chain 1: x =  0.0 (collider groups 0 & 1 -> colliders 0 & 1)
    //   chain 2: x = +0.1 (no collider groups -> no colliders)
    // Collider 0: coincident-endpoint capsule at (-0.05, 0.8, 0), r = 0.08 (shared by chains 0 & 1).
    // Collider 1: sphere at (+0.05, 0.8, 0), r = 0.08 (ONLY on chain 1, NOT chain 0 or 2).
    let nodes = vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        // chain 0: 1 -> 2
        node(Some(0), Vec3::new(-0.1, 1.0, 0.), Quat::IDENTITY),
        node(Some(1), Vec3::new(0., -0.2, 0.), Quat::IDENTITY),
        // chain 1: 3 -> 4
        node(Some(0), Vec3::new(0.0, 1.0, 0.), Quat::IDENTITY),
        node(Some(3), Vec3::new(0., -0.2, 0.), Quat::IDENTITY),
        // chain 2: 5 -> 6
        node(Some(0), Vec3::new(0.1, 1.0, 0.), Quat::IDENTITY),
        node(Some(5), Vec3::new(0., -0.2, 0.), Quat::IDENTITY),
    ];
    let joint = |n| SpringJoint {
        node: n,
        stiffness: 0.2,
        drag: 0.5,
        gravity: Vec3::ZERO,
        radius: 0.02,
    };
    let mut rig = with_joints(nodes);
    rig.springs = SpringSystem {
        colliders: vec![
            // Coincident capsule endpoints (acts identically to a sphere).
            Collider {
                node: 0,
                shape: ColliderShape::Capsule {
                    head: Vec3::new(-0.05, 0.8, 0.),
                    tail: Vec3::new(-0.05, 0.8, 0.),
                    radius: 0.08,
                },
            },
            Collider {
                node: 0,
                shape: ColliderShape::Sphere {
                    center: Vec3::new(0.05, 0.8, 0.),
                    radius: 0.08,
                },
            },
        ],
        collider_groups: vec![
            ColliderGroup {
                name: Some("left_shared".into()),
                colliders: vec![0],
            },
            ColliderGroup {
                name: Some("mid_only".into()),
                colliders: vec![1],
            },
        ],
        springs: vec![
            Spring {
                name: Some("left".into()),
                joints: vec![joint(1), joint(2)],
                collider_groups: vec![0],
                center: None,
                max_angle: None,
            },
            Spring {
                name: Some("mid".into()),
                joints: vec![joint(3), joint(4)],
                collider_groups: vec![0, 1],
                center: None,
                max_angle: None,
            },
            Spring {
                name: Some("right_uncollided".into()),
                joints: vec![joint(5), joint(6)],
                collider_groups: Vec::new(),
                center: None,
                max_angle: None,
            },
        ],
    };

    // First without sheet: verify per-spring filtering and coincident capsule.
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();
    let mut pose = Pose::rest(&rig);
    for _ in 0..60 {
        pose = Pose::rest(&rig);
        solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, FRAME);
    }
    let pos = positions(&rig, &pose, Mat4::IDENTITY);
    // Chain 0 tail (node 2) stays outside collider 0 (reach 0.10):
    assert!(
        pos[2].distance(Vec3::new(-0.05, 0.8, 0.)) >= 0.10 - 1e-4,
        "chain 0 entered coincident capsule collider 0: {}",
        pos[2]
    );
    // Chain 1 tail (node 4) stays outside BOTH collider 0 and collider 1:
    assert!(pos[4].distance(Vec3::new(-0.05, 0.8, 0.)) >= 0.10 - 1e-4);
    assert!(pos[4].distance(Vec3::new(0.05, 0.8, 0.)) >= 0.10 - 1e-4);
    // Chain 2 has NO collider groups: its tail (node 6) stays right at rest (0.1, 0.8, 0),
    // which is only 0.05 m from collider 1's centre (well inside 0.10 reach)!
    assert!(
        pos[6].abs_diff_eq(Vec3::new(0.1, 0.8, 0.), 1e-5),
        "chain 2 with empty collider_groups should ignore collider 1, got {}",
        pos[6]
    );

    // Now test sheet link collider intersection directly:
    // Place two chains at x = -0.15 and x = +0.15, hanging straight down to y = 0.8.
    // Their link runs from (-0.15, 0.8, 0) to (+0.15, 0.8, 0) through (0, 0.8, 0).
    // Place a sphere at (0, 0.8, 0) r = 0.06 (clears both tails, intersects ONLY the link!).
    // Case A: only chain 0 has collider 0 -> intersection is EMPTY -> link stays straight through (0, 0.8, 0).
    // Case B: BOTH chains have collider 0 -> intersection contains collider 0 -> link is pushed clear!
    let make_pair_rig = |b_groups: Vec<usize>| {
        let mut r = with_joints(vec![
            node(None, Vec3::ZERO, Quat::IDENTITY),
            node(Some(0), Vec3::new(-0.15, 1.0, 0.), Quat::IDENTITY),
            node(Some(1), Vec3::new(0., -0.2, 0.), Quat::IDENTITY),
            node(Some(0), Vec3::new(0.15, 1.0, 0.), Quat::IDENTITY),
            node(Some(3), Vec3::new(0., -0.2, 0.), Quat::IDENTITY),
        ]);
        r.springs = SpringSystem {
            colliders: vec![Collider {
                node: 0,
                shape: ColliderShape::Sphere {
                    center: Vec3::new(0., 0.8, -0.02),
                    radius: 0.06,
                },
            }],
            collider_groups: vec![ColliderGroup {
                name: None,
                colliders: vec![0],
            }],
            springs: vec![
                Spring {
                    name: None,
                    joints: vec![joint(1), joint(2)],
                    collider_groups: vec![0],
                    center: None,
                    max_angle: None,
                },
                Spring {
                    name: None,
                    joints: vec![joint(3), joint(4)],
                    collider_groups: b_groups,
                    center: None,
                    max_angle: None,
                },
            ],
        };
        r
    };
    let sheet = Sheet {
        chains: vec![0, 1],
        closed: false,
        ..Sheet::default()
    };
    // Case A: disjoint collider sets -> link does not collide with sphere.
    let rig_disjoint = make_pair_rig(Vec::new());
    let mut solver_disjoint =
        SpringBones::from_rig(&rig_disjoint, std::slice::from_ref(&sheet)).unwrap();
    let mut pose_disjoint = Pose::rest(&rig_disjoint);
    for _ in 0..30 {
        pose_disjoint = Pose::rest(&rig_disjoint);
        solver_disjoint.step(
            &rig_disjoint,
            &mut pose_disjoint,
            Mat4::IDENTITY,
            Vec3::ZERO,
            FRAME,
        );
    }
    let pos_disjoint = positions(&rig_disjoint, &pose_disjoint, Mat4::IDENTITY);
    let mid_disjoint = (pos_disjoint[2] + pos_disjoint[4]) * 0.5;
    assert!(
        mid_disjoint.abs_diff_eq(Vec3::new(0., 0.8, 0.), 1e-4),
        "disjoint link should ignore non-shared collider, midpoint={mid_disjoint}"
    );

    // Case B: shared collider -> link midpoint is pushed clear in +Z.
    let rig_shared = make_pair_rig(vec![0]);
    let mut solver_shared = SpringBones::from_rig(&rig_shared, &[sheet]).unwrap();
    let mut pose_shared = Pose::rest(&rig_shared);
    for _ in 0..30 {
        pose_shared = Pose::rest(&rig_shared);
        solver_shared.step(
            &rig_shared,
            &mut pose_shared,
            Mat4::IDENTITY,
            Vec3::ZERO,
            FRAME,
        );
    }
    let pos_shared = positions(&rig_shared, &pose_shared, Mat4::IDENTITY);
    let mid_shared = (pos_shared[2] + pos_shared[4]) * 0.5;
    assert!(
        mid_shared.distance(Vec3::new(0., 0.8, -0.02)) >= 0.08 - 1e-3,
        "shared link should clear sphere collider, midpoint={mid_shared}"
    );
}

// Plausible defects: centre-space history still experiencing world-space
// inertia when translating/rotating the character with the centre node,
// failing to lag when attachment moves relative to centre, breaking when
// `center` is the root joint itself, or `reset()` leaving stale centre history.
#[wasm_bindgen_test(unsupported = test)]
fn center_space_inertia_relative_motion_root_center_and_reset() {
    // Hierarchy:
    // 0: body (center for spring 0)
    //   1: head_attach (moves relative to body in part 2)
    //     2 -> 3: centered chain (center = Some(0))
    //     4 -> 5: world-space chain (center = None)
    //     6 -> 7: self-centered chain (center = Some(6), root joint itself!)
    let nodes = vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::new(0., 1., 0.), Quat::IDENTITY),
        node(Some(1), Vec3::new(-0.1, 0., 0.), Quat::IDENTITY),
        node(Some(2), Vec3::new(0., -0.3, 0.), Quat::IDENTITY),
        node(Some(1), Vec3::new(0.1, 0., 0.), Quat::IDENTITY),
        node(Some(4), Vec3::new(0., -0.3, 0.), Quat::IDENTITY),
        node(Some(1), Vec3::new(0., 0., 0.1), Quat::IDENTITY),
        node(Some(6), Vec3::new(0., -0.3, 0.), Quat::IDENTITY),
    ];
    let joint = |n| SpringJoint {
        node: n,
        stiffness: 0.5,
        drag: 0.2,
        gravity: Vec3::ZERO,
        radius: 0.01,
    };
    let mut rig = with_joints(nodes);
    rig.springs = SpringSystem {
        colliders: Vec::new(),
        collider_groups: Vec::new(),
        springs: vec![
            Spring {
                name: Some("centered_on_body".into()),
                joints: vec![joint(2), joint(3)],
                collider_groups: Vec::new(),
                center: Some(0),
                max_angle: None,
            },
            Spring {
                name: Some("world_space".into()),
                joints: vec![joint(4), joint(5)],
                collider_groups: Vec::new(),
                center: None,
                max_angle: None,
            },
            Spring {
                name: Some("centered_on_root".into()),
                joints: vec![joint(6), joint(7)],
                collider_groups: Vec::new(),
                center: Some(6),
                max_angle: None,
            },
        ],
    };
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();

    // Part 1: Translate & rotate character + body together rapidly.
    // Centered chains (0 and 2) stay rigidly at rest; world-space chain (1) lags!
    for frame in 0..30 {
        let t = frame as f32 * FRAME;
        let world = Mat4::from_rotation_translation(
            Quat::from_rotation_y(t * 2.0),
            Vec3::new(t * 5.0, 0., -t * 3.0),
        );
        let mut pose = Pose::rest(&rig);
        solver.step(&rig, &mut pose, world, Vec3::ZERO, FRAME);
        assert!(
            pose.nodes[2].rotation.angle_between(Quat::IDENTITY) < 1e-4,
            "frame {frame}: body-centered chain should not lag under world motion, got {}",
            pose.nodes[2].rotation
        );
        assert!(
            pose.nodes[6].rotation.angle_between(Quat::IDENTITY) < 1e-4,
            "frame {frame}: root-centered chain should not lag under world motion, got {}",
            pose.nodes[6].rotation
        );
        if frame == 15 {
            assert!(
                pose.nodes[4].rotation.angle_between(Quat::IDENTITY) > 0.1,
                "world-space chain should lag under world motion"
            );
        }
    }

    // Part 2: Move attachment node 1 relative to center node 0 along +X.
    // Chain 0 (center = 0) now lags relative to node 1; chain 2 (center = 6,
    // which moves with node 1) still stays rigid!
    solver.reset();
    let mut max_centered_lag = 0.0f32;
    for frame in 0..20 {
        let mut pose = Pose::rest(&rig);
        pose.nodes[1].translation.x = frame as f32 * 0.05;
        solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, FRAME);
        let pos = positions(&rig, &pose, Mat4::IDENTITY);
        max_centered_lag = max_centered_lag.max(pos[2].x - pos[3].x);
        assert!(
            pose.nodes[6].rotation.angle_between(Quat::IDENTITY) < 1e-4,
            "root-centered chain should not lag when root moves with head"
        );
    }
    assert!(
        max_centered_lag > 0.02,
        "moving attachment relative to center must restore lag, max_lag={max_centered_lag}"
    );

    // Part 3: External wind swings body-centered chain; then `reset()` clears
    // its centre-space history so the next zero-wind step starts cleanly at rest.
    let mut pose = Pose::rest(&rig);
    for _ in 0..20 {
        pose = Pose::rest(&rig);
        solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::X * 5.0, FRAME);
    }
    assert!(pose.nodes[2].rotation.angle_between(Quat::IDENTITY) > 0.2);
    solver.reset();
    let mut pose_after_reset = Pose::rest(&rig);
    solver.step(
        &rig,
        &mut pose_after_reset,
        Mat4::IDENTITY,
        Vec3::ZERO,
        FRAME,
    );
    assert!(
        pose_after_reset.nodes[2]
            .rotation
            .angle_between(Quat::IDENTITY)
            < 1e-5,
        "reset() must clear centre-space history"
    );
}

// Plausible defects: cone `max_angle` ignored on fixed ticks, violated on
// halfway interpolated ticks, computed from unrotated rest axis instead of
// parent-transformed animated axis, violated in sheet restoration rounds,
// broken on 0.0 / PI / antiparallel push, or overridden by a conflicting collider.
#[wasm_bindgen_test(unsupported = test)]
fn cone_max_angle_fixed_interpolated_parent_sheet_edges_and_collider_precedence() {
    // 1. Fixed ticks, halfway interpolated ticks, rotated parent, opposing gusts.
    let rig_2bone = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::from_rotation_z(0.4)),
        node(Some(1), Vec3::NEG_Y * 0.3, Quat::from_rotation_x(-0.3)),
        node(Some(2), Vec3::NEG_Y * 0.3, Quat::IDENTITY),
    ]);
    let limit = 0.35f32;
    let mut solver = SpringBones::new(
        &rig_2bone,
        &[Chain {
            nodes: vec![1, 2, 3],
            stiffness: 0.2,
            drag: 0.1,
            gravity: 0.,
            radius: 0.01,
            tip: 0.,
            max_angle: Some(limit),
        }],
        &[],
        &[],
    )
    .unwrap();
    // Run at 120 Hz (half-steps!) with strong alternating gusts and rotating world.
    for frame in 1..=120 {
        let t = frame as f32 / 120.;
        let world = Mat4::from_rotation_y(t * 2.0);
        let gust = if (frame / 15) % 2 == 0 {
            Vec3::new(12., 4., 6.)
        } else {
            Vec3::new(-12., 4., -6.)
        };
        let mut pose = Pose::rest(&rig_2bone);
        solver.step(&rig_2bone, &mut pose, world, gust, 1. / 120.);
        // Check each bone's swing angle relative to its own animated direction through solved parent!
        let mut locals = Vec::new();
        pose.local_matrices(&mut locals);
        for (parent_node, bone_node, child_node) in [(0, 1, 2), (1, 2, 3)] {
            let mut globals = vec![None; rig_2bone.nodes.len()];
            let mut walk = Vec::new();
            let g_parent = rig_2bone
                .global(parent_node, &locals, &mut globals, &mut walk)
                .unwrap();
            let animated_global = g_parent * rig_2bone.nodes[bone_node].rest.matrix();
            let solved_global = rig_2bone
                .global(bone_node, &locals, &mut globals, &mut walk)
                .unwrap();
            let child_offset = rig_2bone.nodes[child_node].rest.translation;
            let animated_dir = animated_global.transform_vector3(child_offset).normalize();
            let solved_dir = solved_global.transform_vector3(child_offset).normalize();
            let angle = animated_dir.angle_between(solved_dir);
            assert!(
                angle <= limit + 2e-3,
                "frame {frame} bone {bone_node}: angle {angle} exceeded limit {limit}"
            );
        }
    }

    // 2. Edge values: 0.0 (locked), PI (unrestricted), and antiparallel push.
    let single = rig(&[Vec3::NEG_Y * 0.4]);
    // 0.0 locks bone to animated direction under huge sideways force.
    let mut locked = SpringBones::new(
        &single,
        &[Chain {
            stiffness: 0.,
            max_angle: Some(0.0),
            ..chain(&single)
        }],
        &[],
        &[],
    )
    .unwrap();
    let mut pose = Pose::rest(&single);
    for _ in 0..30 {
        pose = Pose::rest(&single);
        locked.step(&single, &mut pose, Mat4::IDENTITY, Vec3::X * 50., FRAME);
    }
    assert!(pose.nodes[1].rotation.angle_between(Quat::IDENTITY) < 1e-5);

    // PI allows flipping all the way to +Y (180 deg from -Y).
    let mut unrestricted = SpringBones::new(
        &single,
        &[Chain {
            stiffness: 0.,
            drag: 0.4,
            max_angle: Some(PI),
            ..chain(&single)
        }],
        &[],
        &[],
    )
    .unwrap();
    let mut pose = Pose::rest(&single);
    for _ in 0..180 {
        pose = Pose::rest(&single);
        unrestricted.step(
            &single,
            &mut pose,
            Mat4::IDENTITY,
            Vec3::new(0.05, 5.0, 0.),
            FRAME,
        );
    }
    let pos = positions(&single, &pose, Mat4::IDENTITY);
    assert!(
        (pos[2] - pos[1]).normalize().y > 0.98,
        "max_angle = PI must allow full inversion, got {}",
        pos[2] - pos[1]
    );

    // Antiparallel push (+Y against -Y rest axis) with max_angle = FRAC_PI_4 stays finite,
    // preserves exact bone length, and lands on the cone boundary.
    let mut antiparallel = SpringBones::new(
        &single,
        &[Chain {
            stiffness: 0.,
            drag: 1.0,
            max_angle: Some(FRAC_PI_4),
            ..chain(&single)
        }],
        &[],
        &[],
    )
    .unwrap();
    let mut pose = Pose::rest(&single);
    antiparallel.step(
        &single,
        &mut pose,
        Mat4::IDENTITY,
        Vec3::Y * 100.,
        2. * FRAME,
    );
    let pos = positions(&single, &pose, Mat4::IDENTITY);
    let delta = pos[2] - pos[1];
    assert!(delta.is_finite());
    assert!((delta.length() - 0.4).abs() < 1e-4);
    assert!((Vec3::NEG_Y.angle_between(delta.normalize()) - FRAC_PI_4).abs() < 1e-4);

    // 3. Conflicting collider: sphere sits directly on the rest tail, forcing
    // collision push past `max_angle`. Length + `max_angle` take precedence (D-248).
    let tight = 0.25f32;
    let mut conflict = SpringBones::new(
        &single,
        &[Chain {
            stiffness: 0.5,
            radius: 0.02,
            max_angle: Some(tight),
            ..chain(&single)
        }],
        &[],
        &[Collider {
            node: 0,
            shape: ColliderShape::Sphere {
                // Covers the entire cone cap around (0, 0.6, 0).
                center: Vec3::new(0.02, 0.6, 0.),
                radius: 0.3,
            },
        }],
    )
    .unwrap();
    for _ in 0..30 {
        let mut pose = Pose::rest(&single);
        conflict.step(&single, &mut pose, Mat4::IDENTITY, Vec3::ZERO, FRAME);
        let pos = positions(&single, &pose, Mat4::IDENTITY);
        let delta = pos[2] - pos[1];
        assert!(
            (delta.length() - 0.4).abs() < 1e-4,
            "bone length must be preserved under conflict"
        );
        let angle = Vec3::NEG_Y.angle_between(delta.normalize());
        assert!(
            angle <= tight + 2e-3,
            "cone limit must take precedence over conflicting collider: angle={angle} > {tight}"
        );
    }

    // 4. Linked sheet with `max_angle`: strong wind on one chain pulls the
    // linked neighbour, yet BOTH chains obey `max_angle` after sheet restoration.
    let sheet_rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::new(-0.1, 1., 0.), Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y * 0.25, Quat::IDENTITY),
        node(Some(2), Vec3::NEG_Y * 0.25, Quat::IDENTITY),
        node(Some(0), Vec3::new(0.1, 1., 0.), Quat::IDENTITY),
        node(Some(4), Vec3::NEG_Y * 0.25, Quat::IDENTITY),
        node(Some(5), Vec3::NEG_Y * 0.25, Quat::IDENTITY),
    ]);
    let sheet_limit = 0.3f32;
    let mut sheet_solver = SpringBones::new(
        &sheet_rig,
        &[
            Chain {
                nodes: vec![1, 2, 3],
                stiffness: 0.1,
                max_angle: Some(sheet_limit),
                ..Chain::default()
            },
            Chain {
                nodes: vec![4, 5, 6],
                stiffness: 0.1,
                max_angle: Some(sheet_limit),
                ..Chain::default()
            },
        ],
        &[Sheet {
            chains: vec![0, 1],
            closed: false,
            ..Sheet::default()
        }],
        &[],
    )
    .unwrap();
    for _ in 0..40 {
        let mut pose = Pose::rest(&sheet_rig);
        sheet_solver.step_with(
            &sheet_rig,
            &mut pose,
            Mat4::IDENTITY,
            |chain, _| {
                if chain == 0 {
                    Vec3::new(-15., 0., 10.)
                } else {
                    Vec3::new(15., 0., -10.)
                }
            },
            FRAME,
        );
        let mut locals = Vec::new();
        pose.local_matrices(&mut locals);
        for (parent_node, bone_node, child_node) in [(0, 1, 2), (1, 2, 3), (0, 4, 5), (4, 5, 6)] {
            let mut globals = vec![None; sheet_rig.nodes.len()];
            let mut walk = Vec::new();
            let g_parent = sheet_rig
                .global(parent_node, &locals, &mut globals, &mut walk)
                .unwrap();
            let animated_dir = (g_parent * sheet_rig.nodes[bone_node].rest.matrix())
                .transform_vector3(sheet_rig.nodes[child_node].rest.translation)
                .normalize();
            let solved_dir = sheet_rig
                .global(bone_node, &locals, &mut globals, &mut walk)
                .unwrap()
                .transform_vector3(sheet_rig.nodes[child_node].rest.translation)
                .normalize();
            let angle = animated_dir.angle_between(solved_dir);
            assert!(
                angle <= sheet_limit + 2e-3,
                "sheet bone {bone_node}: angle {angle} exceeded {sheet_limit}"
            );
        }
    }
}

// Plausible defects: `step_with` invoking the callback in depth-sorted order
// instead of authored declaration order, passing the wrong chain index or root
// position, invoking on zero-step calls, or failing to cap at 8 ticks on hitches.
#[wasm_bindgen_test(unsupported = test)]
fn step_with_callback_order_opposite_forces_and_exact_invocation_counts() {
    // Chain 0 hangs deeper (off node 2, which belongs to chain 1), so depth
    // sorting solves chain 1 BEFORE chain 0, while `step_with` MUST sample
    // chain 0 BEFORE chain 1 (authored index order)!
    // Chain 2 is a 1-node inert chain (tip = 0) and must NOT be sampled.
    let rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        // chain 1 (shallower): 1 -> 2
        node(Some(0), Vec3::new(0., 1., 0.), Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y * 0.3, Quat::IDENTITY),
        // chain 0 (deeper, hangs from 2): 3 -> 4
        node(Some(2), Vec3::new(0.2, 0., 0.), Quat::IDENTITY),
        node(Some(3), Vec3::NEG_Y * 0.3, Quat::IDENTITY),
        // chain 2 (inert, no tip): 5
        node(Some(0), Vec3::new(-0.5, 1., 0.), Quat::IDENTITY),
    ]);
    let mut solver = SpringBones::new(
        &rig,
        &[
            Chain {
                nodes: vec![3, 4],
                stiffness: 0.5,
                drag: 0.4,
                ..Chain::default()
            },
            Chain {
                nodes: vec![1, 2],
                stiffness: 0.5,
                drag: 0.4,
                ..Chain::default()
            },
            Chain {
                nodes: vec![5],
                tip: 0.,
                ..Chain::default()
            },
        ],
        &[],
        &[],
    )
    .unwrap();

    // 1. Zero-step call (dt = 0.0 and tiny dt < STEP_SECONDS): 0 invocations.
    let mut calls = Vec::new();
    let mut pose = Pose::rest(&rig);
    solver.step_with(
        &rig,
        &mut pose,
        Mat4::IDENTITY,
        |chain, root| {
            calls.push((chain, root));
            Vec3::ZERO
        },
        0.0,
    );
    assert!(calls.is_empty(), "dt=0 must not invoke callback");
    solver.step_with(
        &rig,
        &mut pose,
        Mat4::IDENTITY,
        |chain, root| {
            calls.push((chain, root));
            Vec3::ZERO
        },
        FRAME * 0.5,
    );
    assert!(calls.is_empty(), "sub-step dt must not invoke callback");

    // 2. Multi-step call: 0.5 remaining + 2.5*FRAME = 3.0*FRAME -> exactly 3 ticks * 2 active chains = 6 calls,
    // in strict authored order [0, 1, 0, 1, 0, 1], with animated root positions!
    let world = Mat4::from_translation(Vec3::new(10., 0., 0.));
    let mut pose = Pose::rest(&rig);
    solver.step_with(
        &rig,
        &mut pose,
        world,
        |chain, root| {
            calls.push((chain, root));
            if chain == 0 {
                Vec3::X * 4.0
            } else {
                Vec3::NEG_X * 4.0
            }
        },
        FRAME * 2.5,
    );
    assert_eq!(
        calls.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
        vec![0, 1, 0, 1, 0, 1]
    );
    // Final tick (t = 1.0) sees world translation (+10, 0, 0):
    // chain 0 root (node 3) animated position is (10.2, 0.7, 0);
    // chain 1 root (node 1) animated position is (10.0, 1.0, 0).
    assert!(calls[4].1.abs_diff_eq(Vec3::new(10.2, 0.7, 0.), 1e-4));
    assert!(calls[5].1.abs_diff_eq(Vec3::new(10.0, 1.0, 0.), 1e-4));

    // Opposite forces on chains 0 and 1 at a stationary world produce opposite X deflections!
    solver.reset();
    let mut pose = Pose::rest(&rig);
    for _ in 0..30 {
        pose = Pose::rest(&rig);
        solver.step_with(
            &rig,
            &mut pose,
            world,
            |chain, _| {
                if chain == 0 {
                    Vec3::X * 4.0
                } else {
                    Vec3::NEG_X * 4.0
                }
            },
            FRAME,
        );
    }
    let pos = positions(&rig, &pose, world);
    assert!(
        pos[2].x - pos[1].x < -0.01,
        "chain 1 pushed -X should deflect -X, got {}",
        pos[2].x - pos[1].x
    );
    assert!(
        pos[4].x - pos[3].x > 0.01,
        "chain 0 pushed +X should deflect +X, got {}",
        pos[4].x - pos[3].x
    );

    // 3. Hitch-capped call (dt = 1.0 s -> 60 steps due, capped at 8): exactly 8 * 2 = 16 calls.
    calls.clear();
    let mut pose = Pose::rest(&rig);
    solver.step_with(
        &rig,
        &mut pose,
        world,
        |chain, root| {
            calls.push((chain, root));
            Vec3::ZERO
        },
        1.0,
    );
    assert_eq!(calls.len(), 16, "hitch cap must run exactly 8 ticks");
    assert_eq!(
        calls.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
        vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    );
}

// Plausible defects: non-finite force callback or singular centre transform
// corrupting the supplied Pose (partial write) or leaving NaN state that
// breaks subsequent valid calls.
#[wasm_bindgen_test(unsupported = test)]
fn non_finite_force_and_singular_center_reset_without_corrupting_pose_and_recover() {
    let mut rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y * 0.3, Quat::IDENTITY),
    ]);
    rig.springs = SpringSystem {
        colliders: Vec::new(),
        collider_groups: Vec::new(),
        springs: vec![Spring {
            name: None,
            joints: vec![
                SpringJoint {
                    node: 1,
                    stiffness: 0.5,
                    drag: 0.3,
                    gravity: Vec3::ZERO,
                    radius: 0.01,
                },
                SpringJoint {
                    node: 2,
                    stiffness: 0.5,
                    drag: 0.3,
                    gravity: Vec3::ZERO,
                    radius: 0.01,
                },
            ],
            collider_groups: Vec::new(),
            center: Some(0),
            max_angle: None,
        }],
    };
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();

    // Build up real motion first.
    let mut moved_pose = Pose::rest(&rig);
    for _ in 0..20 {
        moved_pose = Pose::rest(&rig);
        solver.step_with(
            &rig,
            &mut moved_pose,
            Mat4::IDENTITY,
            |_, _| Vec3::X * 5.,
            FRAME,
        );
    }
    assert!(moved_pose.nodes[1].rotation.angle_between(Quat::IDENTITY) > 0.1);

    // 1. Non-finite force on tick 2 of a 3-tick call resets and leaves pose untouched.
    let sentinel = Quat::from_rotation_z(0.123);
    let mut given = Pose::rest(&rig);
    given.nodes[1].rotation = sentinel;
    let mut pose = given.clone();
    let mut tick = 0;
    solver.step_with(
        &rig,
        &mut pose,
        Mat4::IDENTITY,
        |_, _| {
            tick += 1;
            if tick == 2 {
                Vec3::new(f32::NAN, 0., 0.)
            } else {
                Vec3::X * 5.
            }
        },
        FRAME * 3.,
    );
    assert_eq!(pose, given, "non-finite force must leave pose untouched");

    // Subsequent valid call recovers cleanly from rest (no carried momentum).
    let mut recover = Pose::rest(&rig);
    solver.step_with(&rig, &mut recover, Mat4::IDENTITY, |_, _| Vec3::ZERO, FRAME);
    assert!(recover.nodes[1].rotation.angle_between(Quat::IDENTITY) < 1e-5);

    // Build motion again, then pass singular centre node transform (zero scale on node 0).
    for _ in 0..20 {
        let mut p = Pose::rest(&rig);
        solver.step_with(&rig, &mut p, Mat4::IDENTITY, |_, _| Vec3::X * 5., FRAME);
    }
    let mut singular_given = Pose::rest(&rig);
    singular_given.nodes[0].scale = Vec3::new(0., 1., 1.);
    singular_given.nodes[1].rotation = sentinel;
    let mut singular_pose = singular_given.clone();
    solver.step_with(
        &rig,
        &mut singular_pose,
        Mat4::IDENTITY,
        |_, _| Vec3::ZERO,
        FRAME,
    );
    assert_eq!(
        singular_pose, singular_given,
        "singular center transform must leave pose untouched"
    );

    // Subsequent valid call recovers cleanly.
    let mut recover2 = Pose::rest(&rig);
    solver.step_with(
        &rig,
        &mut recover2,
        Mat4::IDENTITY,
        |_, _| Vec3::ZERO,
        FRAME,
    );
    assert!(recover2.nodes[1].rotation.angle_between(Quat::IDENTITY) < 1e-5);
}

// Plausible defect: `SpringBones::from_rig` failing to reject invalid centres,
// collider groups, group colliders, or out-of-range joint values.
#[wasm_bindgen_test(unsupported = test)]
fn from_rig_refusals_cover_centers_groups_and_joint_values() {
    let base = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y * 0.2, Quat::IDENTITY),
        node(Some(2), Vec3::NEG_Y * 0.2, Quat::IDENTITY),
        node(Some(0), Vec3::X, Quat::IDENTITY),
    ]);
    let joint = |n| SpringJoint {
        node: n,
        stiffness: 1.0,
        drag: 0.5,
        gravity: Vec3::ZERO,
        radius: 0.0,
    };

    // Out-of-range center node.
    let mut r = base.clone();
    r.springs.springs.push(Spring {
        name: None,
        joints: vec![joint(1), joint(2)],
        collider_groups: Vec::new(),
        center: Some(9),
        max_angle: None,
    });
    assert_eq!(
        SpringBones::from_rig(&r, &[]).err(),
        Some(SpringBonesError::CenterNode { chain: 0, node: 9 })
    );

    // Center not ancestor of first joint (node 4 is sibling).
    r.springs.springs[0].center = Some(4);
    assert_eq!(
        SpringBones::from_rig(&r, &[]).err(),
        Some(SpringBonesError::InvalidCenter { chain: 0, node: 4 })
    );

    // Center descending from another spring's joint path.
    let mut r2 = base.clone();
    r2.springs.springs = vec![
        Spring {
            name: None,
            joints: vec![joint(1), joint(2)],
            collider_groups: Vec::new(),
            center: None,
            max_angle: None,
        },
        Spring {
            name: None,
            joints: vec![joint(3)],
            collider_groups: Vec::new(),
            center: Some(3),
            max_angle: None,
        },
    ];
    assert_eq!(
        SpringBones::from_rig(&r2, &[]).err(),
        Some(SpringBonesError::InvalidCenter { chain: 1, node: 3 })
    );

    // Invalid group collider index (even on an unused group!).
    let mut r3 = base.clone();
    r3.springs.collider_groups.push(ColliderGroup {
        name: None,
        colliders: vec![0],
    });
    assert_eq!(
        SpringBones::from_rig(&r3, &[]).err(),
        Some(SpringBonesError::GroupCollider {
            group: 0,
            collider: 0,
        })
    );

    // Invalid collider group index on spring.
    let mut r4 = base.clone();
    r4.springs.springs.push(Spring {
        name: None,
        joints: vec![joint(1), joint(2)],
        collider_groups: vec![0],
        center: None,
        max_angle: None,
    });
    assert_eq!(
        SpringBones::from_rig(&r4, &[]).err(),
        Some(SpringBonesError::ColliderGroup { chain: 0, group: 0 })
    );

    // Non-finite joint gravity.
    let mut r5 = base;
    let mut bad = joint(1);
    bad.gravity = Vec3::new(f32::INFINITY, 0., 0.);
    r5.springs.springs.push(Spring {
        name: None,
        joints: vec![bad, joint(2)],
        collider_groups: Vec::new(),
        center: None,
        max_angle: None,
    });
    assert_eq!(
        SpringBones::from_rig(&r5, &[]).err(),
        Some(SpringBonesError::ChainValue {
            chain: 0,
            field: ChainField::Gravity,
        })
    );
}

fn hanging_spring(root: usize, center: Option<usize>) -> Spring {
    let joint = |node| SpringJoint {
        node,
        stiffness: 0.,
        drag: 1.,
        gravity: Vec3::ZERO,
        radius: 0.,
    };
    Spring {
        name: None,
        joints: vec![joint(root), joint(root + 1)],
        center,
        collider_groups: vec![],
        max_angle: None,
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn a_bent_tail_follows_the_animated_center_between_ticks() {
    let mut rig = rig(&[Vec3::NEG_Y]);
    rig.springs.springs.push(hanging_spring(1, Some(0)));
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();
    // A single unit push along X bends the unit bone by 45 degrees.
    // The second tick displays that bend, with no further acceleration.
    for force in [Vec3::X * 60., Vec3::ZERO] {
        solver.step(&rig, &mut Pose::rest(&rig), Mat4::IDENTITY, force, FRAME);
    }
    for dt in [0., FRAME * 0.5] {
        let mut pose = Pose::rest(&rig);
        pose.nodes[0].rotation = Quat::from_rotation_y(2. * FRAC_PI_4);
        solver.step_with(
            &rig,
            &mut pose,
            Mat4::IDENTITY,
            |_, _| panic!("unexpected tick"),
            dt,
        );
        let pos = positions(&rig, &pose, Mat4::IDENTITY);
        // +90 around Y carries the sideways bend from +X to -Z.
        let expected = Vec3::new(0., -1., -1.).normalize();
        assert!((pos[2] - pos[1]).abs_diff_eq(expected, 1e-5), "{pos:?}");
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn mixed_center_sheet_shares_world_space_lag_across_the_link() {
    let mut rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y, Quat::IDENTITY),
        node(Some(0), Vec3::Y + Vec3::X, Quat::IDENTITY),
        node(Some(3), Vec3::NEG_Y, Quat::IDENTITY),
    ]);
    rig.springs.springs = vec![hanging_spring(1, Some(0)), hanging_spring(3, None)];
    let mut solver = SpringBones::from_rig(
        &rig,
        &[Sheet {
            chains: vec![0, 1],
            closed: false,
            ..Sheet::default()
        }],
    )
    .unwrap();
    solver.step(
        &rig,
        &mut Pose::rest(&rig),
        Mat4::IDENTITY,
        Vec3::ZERO,
        FRAME,
    );
    // Only the world-space tail initially lags. The horizontal unit link
    // shares a small displacement equally to first order.
    let world = Mat4::from_translation(Vec3::X * 0.04);
    // Move the full distance in one tick, then hold to display that tick.
    solver.step(&rig, &mut Pose::rest(&rig), world, Vec3::ZERO, FRAME);
    let mut pose = Pose::rest(&rig);
    solver.step(&rig, &mut pose, world, Vec3::ZERO, FRAME);
    let pos = positions(&rig, &pose, world);
    for (root, tail) in [(1, 2), (3, 4)] {
        assert!((pos[root].distance(pos[tail]) - 1.).abs() < 1e-5);
        assert!((pos[root].x - pos[tail].x - 0.02).abs() < 1e-4, "{pos:?}");
    }
    assert!((pos[2].distance(pos[4]) - 1.).abs() < 1e-5);
}

#[wasm_bindgen_test(unsupported = test)]
fn overflowing_force_plus_gravity_aborts_all_bones_and_clears_motion() {
    let mut rig = rig(&[Vec3::NEG_Y]);
    let mut spring = hanging_spring(1, None);
    spring.joints[0].gravity = Vec3::X * 2e38;
    rig.springs.springs.push(spring);
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();
    // Cancel gravity while establishing a visible bend. The next call
    // instead adds two finite +X terms, overflowing before integration.
    let mut bent = Pose::rest(&rig);
    solver.step(
        &rig,
        &mut bent,
        Mat4::IDENTITY,
        Vec3::new(-2e38, 0., 60.),
        2. * FRAME,
    );
    assert!(bent.nodes[1].rotation.angle_between(Quat::IDENTITY) > 0.5);
    let given = Pose::rest(&rig);
    let mut pose = given.clone();
    solver.step_with(
        &rig,
        &mut pose,
        Mat4::IDENTITY,
        |_, _| Vec3::X * 2e38,
        FRAME,
    );
    assert_eq!(pose, given);
    let mut fresh = Pose::rest(&rig);
    solver.step(&rig, &mut fresh, Mat4::IDENTITY, Vec3::ZERO, 0.);
    assert_eq!(fresh, Pose::rest(&rig));
}

#[wasm_bindgen_test(unsupported = test)]
fn singular_later_frame_discards_earlier_turns_during_tick_and_interpolation() {
    let rig = rig(&[Vec3::NEG_Y, Vec3::NEG_Y]);
    for dt in [0., FRAME] {
        let mut solver = SpringBones::new(&rig, &[chain(&rig)], &[], &[]).unwrap();
        let mut bent = Pose::rest(&rig);
        solver.step(&rig, &mut bent, Mat4::IDENTITY, Vec3::X * 60., 2. * FRAME);
        assert!(bent.nodes[1].rotation.angle_between(Quat::IDENTITY) > 0.5);
        let mut given = Pose::rest(&rig);
        given.nodes[2].scale.x = 0.;
        let mut pose = given.clone();
        solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, dt);
        assert_eq!(pose, given);
        let mut fresh = Pose::rest(&rig);
        solver.step(&rig, &mut fresh, Mat4::IDENTITY, Vec3::ZERO, 0.);
        assert_eq!(fresh, Pose::rest(&rig));
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn overflowing_world_root_never_reaches_force_callback() {
    let rig = rig(&[Vec3::NEG_Y]);
    let mut solver = SpringBones::new(&rig, &[chain(&rig)], &[], &[]).unwrap();
    solver.step(
        &rig,
        &mut Pose::rest(&rig),
        Mat4::IDENTITY,
        Vec3::ZERO,
        FRAME,
    );
    let mut pose = Pose::rest(&rig);
    pose.nodes[1].translation.x = 2e38;
    let given = pose.clone();
    solver.step_with(
        &rig,
        &mut pose,
        Mat4::from_translation(Vec3::X * 2e38),
        |_, _| panic!("invalid world root"),
        FRAME,
    );
    assert_eq!(pose, given);
}

#[wasm_bindgen_test(unsupported = test)]
fn large_capsule_collides_without_f32_dot_overflow() {
    // 1. Single bone whose rest tail lies at (1, 0, 0), strictly inside a
    // ±1e20 X-axis capsule centred along y = -0.1, z = 0 (reach = 0.4 + 0.1 = 0.5).
    // Axial cancellation at x = 1 would project to (0, -0.1, 0) (dist 1.005 > 0.5)
    // and miss the collision entirely.
    let rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::new(1., 1., 0.), Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y, Quat::IDENTITY),
    ]);
    let collider = Collider {
        node: 0,
        shape: ColliderShape::Capsule {
            head: Vec3::new(-1e20, -0.1, 0.),
            tail: Vec3::new(2e20, -0.1, 0.),
            radius: 0.4,
        },
    };
    let mut c = Chain::from_root(&rig, 1);
    c.radius = 0.1;
    let mut solver = SpringBones::new(&rig, &[c], &[], &[collider]).unwrap();
    let mut pose = Pose::rest(&rig);
    for _ in 0..4 {
        pose = Pose::rest(&rig);
        solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, FRAME);
    }
    let tail = positions(&rig, &pose, Mat4::IDENTITY)[2];
    let dist_to_axis = Vec3::new(0., tail.y + 0.1, tail.z).length();
    assert!(
        dist_to_axis >= 0.495,
        "large capsule must push tail from (1,0,0) outside radius 0.5 (got dist {dist_to_axis}, tail {tail:?})"
    );
    assert!(
        pose.nodes[1].rotation.angle_between(Quat::IDENTITY) > 0.3,
        "collision must deflect bone away from capsule axis, got {:?}",
        pose.nodes[1].rotation
    );

    // 2. Sheet link straddling an asymmetric vertical (1, 1, 0.1)..(1, 1e20, 0.1)
    // capsule right at its head (y = 1): endpoints at x = 0.2 and x = 1.8 are
    // clear of reach 0.5, while the link midpoint at (1, 1, 0) penetrates the
    // capsule head by 0.4 m and must be pushed horizontally in -Z (a naive
    // bounding-sphere test around midpoint y = 5e19 would falsely reject it).
    let sheet_rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::new(0.2, 2., 0.), Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y, Quat::IDENTITY),
        node(Some(0), Vec3::new(1.8, 2., 0.), Quat::IDENTITY),
        node(Some(3), Vec3::NEG_Y, Quat::IDENTITY),
    ]);
    let vertical_capsule = Collider {
        node: 0,
        shape: ColliderShape::Capsule {
            head: Vec3::new(1., 1., 0.1),
            tail: Vec3::new(1., 1e20, 0.1),
            radius: 0.4,
        },
    };
    let mut c0 = Chain::from_root(&sheet_rig, 1);
    let mut c1 = Chain::from_root(&sheet_rig, 3);
    c0.radius = 0.1;
    c1.radius = 0.1;
    let sheet = Sheet {
        chains: vec![0, 1],
        closed: false,
        ..Sheet::default()
    };
    let mut sheet_solver =
        SpringBones::new(&sheet_rig, &[c0, c1], &[sheet], &[vertical_capsule]).unwrap();
    let mut sheet_pose = Pose::rest(&sheet_rig);
    for _ in 0..6 {
        sheet_pose = Pose::rest(&sheet_rig);
        sheet_solver.step(
            &sheet_rig,
            &mut sheet_pose,
            Mat4::IDENTITY,
            Vec3::ZERO,
            FRAME,
        );
    }
    let pos = positions(&sheet_rig, &sheet_pose, Mat4::IDENTITY);
    let mid = (pos[2] + pos[4]) * 0.5;
    let mid_dist = Vec3::new(mid.x - 1., 0., mid.z - 0.1).length();
    assert!(
        mid_dist >= 0.495,
        "sheet link must be pushed out of ±1e20 capsule (got mid dist {mid_dist}, mid {mid:?})"
    );

    // 3. Oblique asymmetric huge capsule (-1e20, -3e20, 0.1)..(2e20, 6e20, 0.1):
    // rest tail at the origin (0, 0, 0) lies 0.1 m from the axis (inside reach 0.5).
    let oblique_rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y, Quat::IDENTITY),
    ]);
    let oblique_capsule = Collider {
        node: 0,
        shape: ColliderShape::Capsule {
            head: Vec3::new(-1e20, -3e20, 0.1),
            tail: Vec3::new(2e20, 6e20, 0.1),
            radius: 0.4,
        },
    };
    let mut co = Chain::from_root(&oblique_rig, 1);
    co.radius = 0.1;
    let mut oblique_solver =
        SpringBones::new(&oblique_rig, &[co], &[], &[oblique_capsule]).unwrap();
    let mut oblique_pose = Pose::rest(&oblique_rig);
    for _ in 0..4 {
        oblique_pose = Pose::rest(&oblique_rig);
        oblique_solver.step(
            &oblique_rig,
            &mut oblique_pose,
            Mat4::IDENTITY,
            Vec3::ZERO,
            FRAME,
        );
    }
    let otail = positions(&oblique_rig, &oblique_pose, Mat4::IDENTITY)[2];
    // Distance from line (t, 3t, 0.1) with unit dir (1, 3, 0)/sqrt(10).
    let odir = Vec3::new(1., 3., 0.).normalize();
    let orel = otail - Vec3::new(0., 0., 0.1);
    let odist = (orel - odir * orel.dot(odir)).length();
    assert!(
        odist >= 0.495,
        "oblique huge capsule must push origin tail outside radius 0.5 (got dist {odist}, tail {otail:?})"
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn unused_collider_with_zero_scale_does_not_reset_active_springs() {
    let mut rig = with_joints(vec![
        node(None, Vec3::ZERO, Quat::IDENTITY),
        node(Some(0), Vec3::Y, Quat::IDENTITY),
        node(Some(1), Vec3::NEG_Y * 0.5, Quat::IDENTITY),
        node(Some(0), Vec3::X * 2., Quat::IDENTITY), // unused collider attachment
    ]);
    rig.springs = SpringSystem {
        colliders: vec![Collider {
            node: 3,
            shape: ColliderShape::Sphere {
                center: Vec3::ZERO,
                radius: 0.2,
            },
        }],
        collider_groups: vec![ColliderGroup {
            name: None,
            colliders: vec![0],
        }],
        springs: vec![Spring {
            name: None,
            joints: vec![
                SpringJoint {
                    node: 1,
                    stiffness: 0.5,
                    drag: 0.3,
                    gravity: Vec3::ZERO,
                    radius: 0.05,
                },
                SpringJoint {
                    node: 2,
                    stiffness: 0.5,
                    drag: 0.3,
                    gravity: Vec3::ZERO,
                    radius: 0.05,
                },
            ],
            collider_groups: Vec::new(), // does not reference group 0
            center: None,
            max_angle: None,
        }],
    };
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();
    let mut pose = Pose::rest(&rig);
    for _ in 0..10 {
        pose = Pose::rest(&rig);
        pose.nodes[3].scale = Vec3::ZERO; // zero scale on unused collider node
        solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::X * 10., FRAME);
    }
    assert!(
        pose.nodes[1].rotation.angle_between(Quat::IDENTITY) > 0.1,
        "unused zero-scale collider must not reset active spring: {:?}",
        pose.nodes[1].rotation
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn per_bone_force_samples_pre_tick_velocity_and_skips_inert_bones() {
    let rig = rig(&[Vec3::ZERO, Vec3::X, Vec3::X, Vec3::X]);
    let mut chain = chain(&rig);
    chain.stiffness = 0.;
    let mut solver = SpringBones::new(&rig, &[chain], &[], &[]).unwrap();
    let mut pose = Pose::rest(&rig);
    let mut samples = Vec::new();
    solver.step_with_bones(&rig, &mut pose, Mat4::IDENTITY, 2. * FRAME, |s| {
        samples.push(s);
        if s.bone == 0 {
            Vec3::Y * 60.
        } else {
            Vec3::ZERO
        }
    });
    assert_eq!(samples.len(), 6);
    for (i, s) in samples[..3].iter().enumerate() {
        assert_eq!((s.bone, s.fraction), (i, [0., 0.5, 1.][i]));
        assert_eq!(s.tail_world, Vec3::Y + Vec3::X * (i + 1) as f32);
        assert_eq!(s.velocity_world, Vec3::ZERO);
    }
    // A unit sideways displacement turns the first unit segment 45 degrees.
    let tail = Vec3::Y + (Vec3::X + Vec3::Y).normalize();
    assert!(samples[3].tail_world.abs_diff_eq(tail, 1e-5));
    assert!(
        samples[3]
            .velocity_world
            .abs_diff_eq((tail - Vec3::new(1., 1., 0.)) * 60., 1e-4)
    );
    // Interpolation at the second tick displays the first solved pose.
    let drawn = positions(&rig, &pose, Mat4::IDENTITY);
    for (i, sample) in samples[3..].iter().enumerate() {
        assert!(drawn[i + 3].abs_diff_eq(sample.tail_world, 1e-5));
    }
    assert!(
        drawn[4].y < drawn[3].y,
        "the unforced second segment should trail below the first"
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn single_tail_samples_use_authored_indices_and_failed_force_discards_tick() {
    let (rig, mut chains) = hanging(&[Vec3::X, Vec3::Y], &[1, 1], -Vec3::Y);
    chains.reverse();
    let mut solver = SpringBones::new(&rig, &chains, &[], &[]).unwrap();
    let mut pose = Pose::rest(&rig);
    let mut seen = Vec::new();
    solver.step_with_bones(&rig, &mut pose, Mat4::IDENTITY, FRAME, |s| {
        seen.push((s.chain, s.bone, s.fraction, s.tail_world));
        if s.chain == 0 { Vec3::Z } else { Vec3::NAN }
    });
    assert_eq!(
        seen,
        [
            (0, 0, 1., Vec3::Y * (1. + BONE)),
            (1, 0, 1., Vec3::X * (1. + BONE))
        ]
    );
    assert_eq!(pose, Pose::rest(&rig));
    solver.step_with_bones(&rig, &mut pose, Mat4::IDENTITY, FRAME, |s| {
        assert_eq!(s.velocity_world, Vec3::ZERO);
        Vec3::ZERO
    });
}

#[wasm_bindgen_test(unsupported = test)]
fn plane_contacts_respect_clearance_reach_and_deepest_link_endpoint() {
    let plane = ColliderShape::Plane {
        offset: Vec3::Y,
        normal: Vec3::Y * 3.,
    }
    .placed(Mat4::IDENTITY);
    assert_eq!(plane.collide(0.5, Vec3::X), Vec3::new(1., 1.5, 0.));
    assert_eq!(plane.collide(0.5, Vec3::Y * 2.), Vec3::Y * 2.);
    // A radius-five sphere cut three above its centre has radius four.
    let on_circle = plane.onto_reach(2., Vec3::ZERO, 5., -Vec3::Y * 5., Vec3::Z);
    assert_eq!(on_circle, Vec3::new(0., 3., 4.));
    for (start, end, along) in [(Vec3::Y, -Vec3::Y, 1.), (-Vec3::Y, Vec3::Y, 0.)] {
        assert_eq!(
            plane.push_segment(0.5, start, end),
            Ok(Some((along, Vec3::Y * 2.5)))
        );
    }
    let oblique = ColliderShape::Plane {
        offset: Vec3::X,
        normal: Vec3::X + Vec3::Y,
    }
    .placed(Mat4::from_scale(Vec3::new(2., 1., 1.)));
    // The transformed plane through (2,0,0) and (0,1,0) is x + 2y = 2.
    assert!(
        oblique
            .collide(0., Vec3::ZERO)
            .abs_diff_eq(Vec3::new(0.4, 0.8, 0.), 1e-6)
    );
    let rig = rig(&[Vec3::X]);
    for normal in [Vec3::ZERO, Vec3::NAN, Vec3::INFINITY] {
        let bad = Collider {
            node: 0,
            shape: ColliderShape::Plane {
                offset: Vec3::ZERO,
                normal,
            },
        };
        assert_eq!(
            SpringBones::new(&rig, &[chain(&rig)], &[], &[bad]).err(),
            Some(SpringBonesError::ColliderShape { collider: 0 })
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn sheet_diagonals_restore_a_sheared_cell_and_stiffness_softens_distance_correction() {
    let (rig, chains) = hanging(&[Vec3::Y, Vec3::Y + Vec3::X], &[2, 2], -Vec3::Y * BONE);
    let solver = |stiffness, shear| {
        SpringBones::new(
            &rig,
            &chains,
            &[Sheet {
                chains: vec![0, 1],
                shear,
                stiffness,
                ..Sheet::default()
            }],
            &[],
        )
    };
    for bad in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
        assert_eq!(
            solver(bad, true).err(),
            Some(SpringBonesError::SheetStiffness { sheet: 0 })
        );
    }
    for shear in [false, true] {
        let mut solver = solver(1., shear).unwrap();
        solver.step(
            &rig,
            &mut Pose::rest(&rig),
            Mat4::IDENTITY,
            Vec3::ZERO,
            FRAME,
        );
        // Translate the right edge down without changing either horizontal length
        // by rotating the two width vectors together into the cloth.
        let width = Vec3::new(0.8, -0.6, 0.);
        for (bone, tail) in solver.bones.iter_mut().zip([
            Vec3::ZERO,
            -Vec3::Y * BONE,
            width,
            width - Vec3::Y * BONE,
        ]) {
            bone.tail = tail;
        }
        let diagonal =
            |a: usize, b: usize, bones: &[super::Bone]| bones[a].tail.distance(bones[b].tail);
        let long = diagonal(0, 3, &solver.bones);
        let short = diagonal(1, 2, &solver.bones);
        super::pull(&mut solver.bones, &solver.links).unwrap();
        if shear {
            assert!(diagonal(0, 3, &solver.bones) < long - 0.01);
            assert!(diagonal(1, 2, &solver.bones) > short + 0.01);
        } else {
            assert!((diagonal(0, 3, &solver.bones) - long).abs() < 1e-6);
            assert!((diagonal(1, 2, &solver.bones) - short).abs() < 1e-6);
        }
    }
    for (stiffness, expected) in [(0., 3.), (0.25, 2.5), (1., 1.)] {
        let mut solver = solver(stiffness, false).unwrap();
        solver.step(
            &rig,
            &mut Pose::rest(&rig),
            Mat4::IDENTITY,
            Vec3::ZERO,
            FRAME,
        );
        solver.bones[0].tail = Vec3::ZERO;
        solver.bones[2].tail = Vec3::X * 3.;
        super::pull(&mut solver.bones, &solver.links).unwrap();
        assert!((solver.bones[0].tail.distance(solver.bones[2].tail) - expected).abs() < 1e-6);
    }
}

fn centred_spring_above_plane(bone: Vec3, height: f32) -> Rig {
    let mut rig = rig(&[bone]);
    let mut spring = hanging_spring(1, Some(0));
    spring.collider_groups.push(0);
    spring.joints[0].radius = 0.1;
    rig.springs.springs.push(spring);
    rig.springs.collider_groups.push(ColliderGroup {
        name: None,
        colliders: vec![0],
    });
    rig.springs.colliders.push(Collider {
        node: 0,
        shape: ColliderShape::Plane {
            offset: Vec3::Y * height,
            normal: Vec3::Y,
        },
    });
    rig
}

#[wasm_bindgen_test(unsupported = test)]
fn centred_spring_keeps_a_small_plane_correction_before_the_first_tick() {
    // The horizontal tail at y=1 needs 0.0002 more clearance for its 0.1 radius.
    let rig = centred_spring_above_plane(Vec3::X, 0.9002);
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();
    let mut pose = Pose::rest(&rig);
    solver.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, 0.);
    let tail = positions(&rig, &pose, Mat4::IDENTITY)[2];
    assert!((tail.y - 1.0002).abs() < 1e-6, "{tail}");
}

#[wasm_bindgen_test(unsupported = test)]
fn centred_samples_follow_the_moving_plane_without_false_velocity() {
    let rig = centred_spring_above_plane(Vec3::NEG_Y, 0.3);
    let mut solver = SpringBones::from_rig(&rig, &[]).unwrap();
    solver.step(
        &rig,
        &mut Pose::rest(&rig),
        Mat4::IDENTITY,
        Vec3::ZERO,
        2. * FRAME,
    );
    let world = Mat4::from_translation(Vec3::new(2., 3., 0.));
    let mut pose = Pose::rest(&rig);
    let mut sample = None;
    solver.step_with_bones(&rig, &mut pose, world, FRAME, |s| {
        sample = Some(s);
        Vec3::ZERO
    });
    let s = sample.unwrap();
    // At rest on the moving plane, the unit bone's vertical drop is 0.6.
    assert!((s.tail_world.y - 3.4).abs() < 1e-5);
    assert!((s.tail_world.distance(Vec3::new(2., 4., 0.)) - 1.).abs() < 1e-5);
    assert!(s.velocity_world.length() < 1e-4);
    assert!(positions(&rig, &pose, world)[2].abs_diff_eq(s.tail_world, 1e-5));
}

#[wasm_bindgen_test(unsupported = test)]
fn plane_reverses_a_downward_bone_in_the_drawn_and_settled_pose() {
    let rig = rig(&[Vec3::NEG_Y]);
    for normal in [Vec3::Y, Vec3::Y * 1e-25] {
        let plane = Collider {
            node: 0,
            shape: ColliderShape::Plane {
                offset: Vec3::Y * 1.2,
                normal,
            },
        };
        let mut springs = SpringBones::new(&rig, &[chain(&rig)], &[], &[plane]).unwrap();
        // No tick yet. The write pass alone must lift the tail above y=1.2.
        let mut pose = Pose::rest(&rig);
        springs.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, 0.);
        let tail = positions(&rig, &pose, Mat4::IDENTITY)[2];
        assert!(tail.abs_diff_eq(Vec3::Y * 2., 1e-6), "{tail}");

        // Run one tick in contact, then lift the head clear. At the next tick
        // the previous turn is drawn with no collision to correct a bad solve.
        let mut pose = Pose::rest(&rig);
        springs.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, FRAME);
        let mut pose = Pose::rest(&rig);
        pose.nodes[1].translation = Vec3::Y * 3.;
        springs.step(&rig, &mut pose, Mat4::IDENTITY, Vec3::ZERO, FRAME);
        let tail = positions(&rig, &pose, Mat4::IDENTITY)[2];
        assert!(tail.abs_diff_eq(Vec3::Y * 4., 1e-6), "{tail}");
    }
}
