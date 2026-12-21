use super::*;
use crate::deformation::{Node, Transform};
use wasm_bindgen_test::wasm_bindgen_test;

const JOINTS: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];

fn rig() -> Rig {
    let mut nodes = vec![Node {
        name: None,
        parent: None,
        rest: Transform::IDENTITY,
    }];
    for x in [-0.1, 0.1] {
        let start = nodes.len();
        for (parent, translation) in [
            (0, Vec3::X * x),
            (start, Vec3::new(0., -0.4, 0.2)),
            (start + 1, Vec3::new(0., -0.4, -0.2)),
        ] {
            nodes.push(Node {
                name: None,
                parent: Some(parent),
                rest: Transform {
                    translation,
                    ..Transform::IDENTITY
                },
            });
        }
    }
    Rig {
        nodes,
        ..Rig::default()
    }
}

fn feet() -> [MotionFoot; 2] {
    [1, 4].map(|i| MotionFoot {
        leg: TwoBoneIk::new(i, i + 1, i + 2),
        knee_axis: Vec3::X,
        ankle_from_shoe: Quat::IDENTITY,
        sole: [
            Vec3::new(0., -0.1, -0.05),
            Vec3::new(0., -0.1, 0.1),
            Vec3::new(0., -0.08, 0.14),
        ],
        half_width: 0.04,
        margin: 0.,
    })
}

struct TestRow {
    root: MotionRoot,
    features: [f32; 30],
    hip: Vec3,
    contacts: [f32; 2],
    rotations: [Quat; 7],
}

fn database(
    takes: usize,
    feature: usize,
    mut edit: impl FnMut(usize, usize, &mut TestRow),
) -> MotionDatabase {
    let mut weights = [0.; 30];
    weights[feature] = 10.;
    let mut features = Vec::new();
    let mut clips = Vec::new();
    for take in 0..takes {
        let mut frames = Vec::new();
        let mut rotations = Vec::new();
        for i in 0..48 {
            let mut row = TestRow {
                root: MotionRoot::default(),
                features: [0.; 30],
                hip: Vec3::Y * 0.9,
                contacts: [0.; 2],
                rotations: [Quat::IDENTITY; 7],
            };
            edit(take, i, &mut row);
            features.push(row.features);
            frames.push(MotionFrame {
                root: row.root,
                hip: row.hip,
                contacts: Some(row.contacts),
            });
            rotations.extend(row.rotations);
        }
        clips.push(MotionTake::new(&frames, &rotations).unwrap());
    }
    let bytes = database::codec::encode(&clips, &features, weights).unwrap();
    MotionDatabase::from_bytes(&bytes, 7).unwrap()
}

struct Floor {
    root: MotionRoot,
    height: Option<f32>,
}
impl CharacterHooks for Floor {
    fn resolve(&mut self, _: MotionRoot, _: &MotionStep) -> MotionRoot {
        self.root
    }
    fn floor_height(&mut self, _: usize, _: Vec3) -> Option<f32> {
        self.height
    }
}

fn stationary() -> MotionTrajectory {
    MotionTrajectory {
        next: MotionRoot::default(),
        future: [MotionRoot::default(); 3],
    }
}

// The first target in the new clip moves across a different axis. A crossfade,
// a velocity estimate from a stationary target, or a repeated frame all fail.
#[wasm_bindgen_test(unsupported = test)]
fn cut_preserves_the_last_displayed_translation_and_spin() {
    let db = database(2, 0, |take, i, r| {
        let t = i as f32;
        let q = if take == 0 {
            r.hip.x = 0.01 * t;
            Quat::from_rotation_z(t * 0.04)
        } else {
            r.features[0] = 1.;
            r.hip.x = 0.3 - t * 0.03;
            Quat::from_rotation_x(0.5 + t * 0.06)
        };
        r.rotations[0] = q;
    });
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut history = [(0f32, Quat::IDENTITY); 2];
    for i in 0..=8 {
        let mut target = stationary();
        if i == 8 {
            target.future[0].pos.x = 1.;
        }
        let step = m
            .tick(&rig, MotionRoot::default(), target, &mut ())
            .unwrap();
        if i == 8 {
            assert!(step.changed);
            assert_eq!(step.source, MotionSource::Locomotion(49));
            let [(x0, q0), (x1, q1)] = history;
            assert!((x1 - x0 - 0.01).abs() < 0.0001);
            assert!((step.hip.x - x1 - (x1 - x0)).abs() < 1e-6);
            let spin = q1 * q0.inverse();
            assert!(spin.abs_diff_eq(Quat::from_rotation_z(0.04), 0.0001));
            assert!(m.pose().nodes[0].rotation.abs_diff_eq(spin * q1, 1e-5));
        }
        history = [history[1], (step.hip.x, m.pose().nodes[0].rotation)];
    }
    m.reset();
    let step = m
        .tick(&rig, MotionRoot::default(), stationary(), &mut ())
        .unwrap();
    assert!(!step.changed && step.hip.x.abs() < 0.0001);
    assert!(m.pose().nodes[0].rotation.abs_diff_eq(Quat::IDENTITY, 1e-6));
}

// The actor's actual ankle is moved by a post-process. A matcher sampling
// its own uncorrected body instead will continue the first take.
#[wasm_bindgen_test(unsupported = test)]
fn next_search_uses_the_solved_ankle_in_heading_space() {
    let db = database(2, 12, |t, _, r| {
        r.features[12] = if t == 0 { -0.1 } else { 0.25 }
    });
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let root = MotionRoot {
        pos: Vec3::new(8., 0., 2.),
        yaw: PI / 2.,
    };
    let trajectory = MotionTrajectory {
        next: root,
        future: [root; 3],
    };
    struct Adjust;
    impl CharacterHooks for Adjust {
        fn secondary(&mut self, _: &Rig, pose: &mut Pose, _: MotionRoot, _: &MotionStep) {
            pose.nodes[1].translation.x = 0.25;
        }
    }
    for _ in 0..8 {
        m.tick(&rig, root, trajectory, &mut Adjust).unwrap();
    }
    let step = m.tick(&rig, root, trajectory, &mut Adjust).unwrap();
    assert!(step.changed && matches!(step.source, MotionSource::Locomotion(48..)));
}

// The world moves beneath a stationary two-foot stance. Reading the raw
// ankle or locking in asset space would drift by 5 cm at the end.
#[wasm_bindgen_test(unsupported = test)]
fn a_planted_sole_stays_in_world_space_across_root_corrections() {
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut ik = IkWorkspace::default();
    for i in 0..11 {
        let root = MotionRoot {
            pos: Vec3::Z * (0.005 * i as f32),
            yaw: 0.,
        };
        m.tick(
            &rig,
            root,
            stationary(),
            &mut Floor {
                root,
                height: Some(0.),
            },
        )
        .unwrap();
        for (j, x) in [(3, -0.1), (6, 0.1)] {
            let ankle = m.pose().node_global(&rig, j, &mut ik).unwrap();
            let point = root.pos + ankle.transform_point3(Vec3::new(0., -0.1, 0.1));
            assert!(point.distance(Vec3::new(x, 0., 0.1)) < 0.001, "{point:?}");
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn misbound_legs_are_rejected() {
    let db = database(1, 0, |_, _, _| {});
    let mut legs = feet();
    legs[0].leg.tip = 6;
    assert!(CharacterAnimator::new(&db, &rig(), &JOINTS, legs).is_err());
}

// A quarter-turn about X in the imported rig puts the pelvis's heading
// axis on local Z. Reading its parent-local Y would select the still take.
#[wasm_bindgen_test(unsupported = test)]
fn pelvis_yaw_is_measured_in_the_same_frame_as_the_database() {
    let db = database(2, 27, |t, i, r| {
        if t == 0 {
            r.rotations[0] = Quat::from_rotation_y(i as f32 / 60.);
        } else {
            r.features[27] = 1.;
        }
    });
    let mut rig = rig();
    rig.nodes[0].parent = Some(7);
    rig.nodes.push(Node {
        name: None,
        parent: None,
        rest: Transform {
            rotation: Quat::from_rotation_x(PI / 2.),
            ..Transform::IDENTITY
        },
    });
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    for _ in 0..8 {
        m.tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
    }
    let step = m
        .tick(&rig, MotionRoot::default(), stationary(), &mut ())
        .unwrap();
    assert!(step.changed && matches!(step.source, MotionSource::Locomotion(48..)));
}

// The last scheduled search can play exactly to the endpoint. Prediction
// must stop there even though another take immediately follows it.
#[wasm_bindgen_test(unsupported = test)]
fn support_lookahead_stops_at_the_take_boundary() {
    let db = database(2, 0, |take, i, r| {
        if take == 0 && i == 47 {
            r.contacts[0] = 1.;
        }
        if take == 1 {
            r.contacts[1] = 1.;
        }
    });
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    for i in 0..=48 {
        let s = m
            .tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
        match i {
            40 => assert!(!s.changed),
            45..=47 => assert_eq!(s.anticipated, [1., 0.]),
            48 => assert!(s.changed && s.source == MotionSource::Locomotion(1)),
            _ => (),
        }
    }
}

// A fresh landing after a gap must not pull the feet back to the old floor anchors.
#[wasm_bindgen_test(unsupported = test)]
fn skipping_grounding_releases_the_old_plants() {
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    for i in 0..3 {
        let root = MotionRoot {
            pos: Vec3::Z * (i as f32 * 0.05),
            yaw: 0.,
        };
        m.tick(
            &rig,
            root,
            stationary(),
            &mut Floor {
                root,
                height: (i != 1).then_some(0.),
            },
        )
        .unwrap();
    }
    let ankle = m
        .pose()
        .node_global(&rig, 3, &mut IkWorkspace::default())
        .unwrap()
        .w_axis;
    assert!(ankle.z.abs() < 0.001);
}

fn action(frames: &[MotionFrame]) -> MotionTake {
    MotionTake::new(frames, &vec![Quat::IDENTITY; frames.len() * JOINTS.len()]).unwrap()
}

fn airborne(hip: Vec3) -> MotionFrame {
    MotionFrame {
        root: MotionRoot::default(),
        hip,
        contacts: None,
    }
}

// A jump ends with the left ankle 35 cm farther right. The old take or a cold
// search would both choose row zero. Downward speed must not survive landing.
#[wasm_bindgen_test(unsupported = test)]
fn landed_pose_selects_new_take_without_falling_through_floor() {
    struct Air;
    impl CharacterHooks for Air {
        fn floor_height(&mut self, _: usize, _: Vec3) -> Option<f32> {
            panic!("grounding a suspended actor")
        }
    }
    let db = database(2, 12, |t, _, r| {
        r.features[12] = if t == 0 { -0.1 } else { 0.25 }
    });
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut root = MotionRoot::default();
    m.tick(&rig, root, stationary(), &mut ()).unwrap();
    let mut jump = [airborne(Vec3::new(0.35, 0.9, 0.)); 61];
    for (i, f) in jump.iter_mut().enumerate() {
        let t = i as f32 / 60.;
        f.root.pos.y = 4. * t * (1. - t);
    }
    m.play(&action(&jump)).unwrap();
    for i in 1..61 {
        let step = m.tick(&rig, root, stationary(), &mut Air).unwrap();
        root = step.root;
        if i == 30 {
            assert!((root.pos.y - 1.).abs() < 1e-5);
        }
    }
    let landed = m.tick(&rig, root, stationary(), &mut ()).unwrap();
    assert_eq!(landed.source, MotionSource::Locomotion(49));
    assert!(landed.root.pos.y.abs() < 1e-5);
    assert!((landed.hip.x - 0.35).abs() < 1e-4);
}

// Interrupt and cancel within the 8-tick search period. All three
// cuts must continue the preceding 1 cm/tick hip translation even though
// the incoming samples and standing take are moving differently.
#[wasm_bindgen_test(unsupported = test)]
fn interruption_and_cancellation_keep_outgoing_velocity() {
    let db = database(1, 0, |_, i, r| r.hip.x = 0.01 * i as f32);
    let rig = rig();
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let a = action(&[airborne(Vec3::new(-0.4, 0.9, 0.)); 6]);
    let mut second = [airborne(Vec3::new(0.3, 0.9, 0.)); 4];
    second[1].root.pos.z = 0.025;
    let b = action(&second);
    let mut history = [0.; 2];
    for i in 0..=5 {
        match i {
            3 => m.play(&a).unwrap(),
            4 => m.play(&b).unwrap(),
            5 => m.cancel_action(),
            _ => {}
        }
        let step = m
            .tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
        if i < 3 {
            assert!((step.hip.x - 0.01 * i as f32).abs() < 1e-5);
        } else {
            let [x0, x1] = history;
            assert!((step.hip.x - x1 - (x1 - x0)).abs() < 1e-6);
        }
        history = [history[1], step.hip.x];
        if i == 4 {
            // Only the interrupting take travels forward.
            assert!(step.root.pos.z > 0.02);
        }
        if i == 5 {
            assert_eq!(step.source, MotionSource::Locomotion(1));
        }
    }
}

// A posture switch invalidates the old cursor even off the search cadence.
// Repeating the same intent must not cut back to the initial row every tick.
#[wasm_bindgen_test(unsupported = test)]
fn crouch_limits_eligible_takes_without_a_height_snap() {
    let standing = database(1, 0, |_, _, _| {});
    let crouch = database(1, 0, |_, _, r| r.hip.y = 0.52);
    let rig = rig();
    let mut m = CharacterAnimator::new(&standing, &rig, &JOINTS, feet()).unwrap();
    for _ in 0..3 {
        m.tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
    }
    for i in 1..=30 {
        m.set_locomotion(&crouch).unwrap();
        let s = m
            .tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
        if i == 1 {
            assert!((s.hip.y - 0.9).abs() < 1e-5);
        }
        if i == 30 {
            assert!((s.hip.y - 0.52).abs() < 0.001);
        }
    }
}

fn add_arm(rig: &mut Rig, shoulder: Vec3) -> TwoBoneIk {
    let root = rig.nodes.len();
    for (parent, translation) in [
        (0, shoulder),
        (root, Vec3::Z * 0.3),
        (root + 1, Vec3::Z * 0.3),
    ] {
        rig.nodes.push(Node {
            name: None,
            parent: Some(parent),
            rest: Transform {
                translation,
                ..Transform::IDENTITY
            },
        });
    }
    TwoBoneIk::new(root, root + 1, root + 2)
}

// A missed grip before or after a good one must leave the layer in place
// and the other wrist on its hold through consecutive ticks of a climb.
#[wasm_bindgen_test(unsupported = test)]
fn a_failed_grip_preserves_the_other_hand_and_action() {
    struct Climb {
        targets: [HandTarget; 2],
        left: TwoBoneIk,
        presented: usize,
    }
    impl CharacterHooks for Climb {
        fn layers(&mut self, _: &Rig, pose: &mut Pose, _: &MotionStep) {
            pose.nodes[self.left.root].rotation = Quat::from_rotation_y(PI / 2.);
        }
        fn hands(&mut self, _: &MotionStep) -> [Option<HandTarget>; 2] {
            self.targets.map(Some)
        }
        fn secondary(&mut self, _: &Rig, _: &mut Pose, _: MotionRoot, _: &MotionStep) {
            self.presented += 1;
        }
    }
    let mut rig = rig();
    let left = add_arm(&mut rig, Vec3::new(-0.2, 0.3, 0.));
    let right = add_arm(&mut rig, Vec3::new(0.2, 0.3, 0.));
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let grip = HandTarget {
        arm: right,
        position: Vec3::new(0.2, 1.3, 0.3),
        pole: Vec3::X,
        weight: 1.5,
    };
    const TICKS: usize = 6;
    let mut missed = [HandTarget { arm: left, ..grip }; TICKS];
    missed[0].position = Vec3::new(-0.2, 1., 0.); // coincident with the shoulder
    missed[1].pole = Vec3::NAN;
    missed[2].weight = -1.;
    missed[3].weight = f32::NAN;
    missed[4].arm.tip = rig.nodes.len();
    missed[5].weight = f32::INFINITY;
    actor
        .play(&action(&[airborne(Vec3::Y * 0.7); TICKS]))
        .unwrap();
    let mut work = IkWorkspace::default();
    for (i, miss) in missed.into_iter().enumerate() {
        let mut climb = Climb {
            targets: [miss, grip],
            left,
            presented: 0,
        };
        if i % 2 == 1 {
            climb.targets.reverse();
        }
        let step = actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut climb)
            .unwrap();
        assert!(matches!(step.source, MotionSource::Action { frame, .. } if frame == i));
        assert_eq!(climb.presented, 1);
        let mut wrist = |id| {
            actor
                .pose()
                .node_global(&rig, id, &mut work)
                .unwrap()
                .w_axis
                .truncate()
        };
        // The layer turns the straight 60 cm arm from +Z to +X.
        assert!(wrist(left.tip).abs_diff_eq(Vec3::new(0.4, 1., 0.), 1e-5));
        assert!(wrist(right.tip).abs_diff_eq(grip.position, 1e-5));
    }
}

// A constrained wrist has to stay on a world target when the wall clips a
// moving, quarter-turned root. Using the proposal or unrotated pole misses.
#[wasm_bindgen_test(unsupported = test)]
fn climbing_uses_resolved_root_for_travel_and_grip() {
    struct Wall {
        arm: TwoBoneIk,
        grip: Vec3,
    }
    impl CharacterHooks for Wall {
        fn resolve(&mut self, _: MotionRoot, step: &MotionStep) -> MotionRoot {
            let mut r = step.root;
            r.pos.x = r.pos.x.min(3.1);
            r
        }
        fn hands(&mut self, _: &MotionStep) -> [Option<HandTarget>; 2] {
            [
                Some(HandTarget {
                    arm: self.arm,
                    position: self.grip,
                    pole: self.grip + Vec3::Z - Vec3::Y,
                    weight: 1.,
                }),
                None,
            ]
        }
    }
    let mut rig = rig();
    let arm = add_arm(&mut rig, Vec3::Y * 0.3);
    let db = database(1, 0, |_, _, _| {});
    let mut m = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut climb = [airborne(Vec3::Y * 0.9); 3];
    climb[1].root.pos = Vec3::new(0., 0.1, 0.22);
    climb[2].root.pos = Vec3::new(0., 0.2, 0.17);
    m.play(&action(&climb)).unwrap();
    let mut wall = Wall {
        arm,
        grip: Vec3::new(3.4, 1.45, 0.),
    };
    let mut root = MotionRoot {
        pos: Vec3::X * 3.,
        yaw: PI / 2.,
    };
    for _ in 0..3 {
        root = m.tick(&rig, root, stationary(), &mut wall).unwrap().root;
        let hand = m
            .pose()
            .node_global(&rig, arm.tip, &mut IkWorkspace::default())
            .unwrap()
            .w_axis
            .truncate();
        assert!((root.pos + root.rotation() * hand).distance(wall.grip) < 0.0001);
        let elbow = m
            .pose()
            .node_global(&rig, arm.mid, &mut IkWorkspace::default())
            .unwrap()
            .w_axis
            .truncate();
        assert!((root.pos + root.rotation() * elbow).z > wall.grip.z + 0.05);
    }
    assert!(root.pos.abs_diff_eq(Vec3::new(3.05, 0.2, 0.), 0.0001));
}

// An import can put a rotating shin twist between knee and ankle. The
// joint rolls by a quarter-turn at rest, yet the shoe is flat in world
// space. The new legs are longer and the motion columns are reordered.
#[wasm_bindgen_test(unsupported = test)]
fn longer_legs_restore_the_shoe_under_a_rotated_twist_bone() {
    let mut rig = rig();
    let mut shoes = feet();
    let roll = Quat::from_rotation_z(PI / 2.);
    for shoe in &mut shoes {
        let leg = shoe.leg;
        rig.nodes[leg.mid].rest.translation.y = -0.50;
        rig.nodes[leg.tip].parent = Some(rig.nodes.len());
        rig.nodes[leg.tip].rest.translation = Vec3::ZERO;
        rig.nodes.push(Node {
            name: None,
            parent: Some(leg.mid),
            rest: Transform {
                rotation: roll,
                translation: Vec3::new(0., -0.48, -0.2),
                ..Transform::IDENTITY
            },
        });
        shoe.ankle_from_shoe = roll.inverse();
    }
    let db = database(1, 0, |_, _, row| {
        row.hip.y = 1.06;
        row.contacts.fill(1.);
    });
    let mut actor = CharacterAnimator::new(&db, &rig, &[0, 6, 4, 5, 3, 1, 2], shoes).unwrap();
    let mut work = IkWorkspace::default();
    for _ in 0..5 {
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
        for foot in shoes {
            let ankle = actor
                .pose()
                .node_global(&rig, foot.leg.tip, &mut work)
                .unwrap();
            for point in &foot.sole[..2] {
                // The roll maps the shoe's downward axis to ankle-local -X.
                let local = Vec3::new(-0.1, 0., point.z);
                assert!(ankle.transform_point3(local).y.abs() < 0.002);
            }
            assert!(
                ankle
                    .transform_vector3(Vec3::Z)
                    .abs_diff_eq(Vec3::Z, 0.0001)
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn signed_knee_rate_follows_the_bound_axis() {
    let db = database(2, 28, |take, i, row| {
        if take == 0 {
            row.rotations[2] = Quat::from_rotation_z(-(i as f32) / 60.);
        } else {
            row.features[28] = 1.;
        }
    });
    let rig = rig();
    let mut binding = feet();
    binding[0].knee_axis = Vec3::NEG_Z;
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, binding).unwrap();
    // Isolate the rate of the authored knee during unsupported travel.
    let root = MotionRoot::default();
    let mut air = Floor { root, height: None };
    for _ in 0..8 {
        actor.tick(&rig, root, stationary(), &mut air).unwrap();
    }
    let next = actor.tick(&rig, root, stationary(), &mut air).unwrap();
    assert!(matches!(next.source, MotionSource::Locomotion(48..)));
}

#[wasm_bindgen_test(unsupported = test)]
fn failed_grounding_and_incompatible_layers_stop_before_presentation() {
    struct BrokenLayer;
    impl CharacterHooks for BrokenLayer {
        fn layers(&mut self, _: &Rig, pose: &mut Pose, _: &MotionStep) {
            pose.morph_weights.push(0.);
        }
        fn secondary(&mut self, _: &Rig, _: &mut Pose, _: MotionRoot, _: &MotionStep) {
            panic!("passed an invalid pose to presentation");
        }
    }
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    let mut rig = rig();
    let root = MotionRoot::default();
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    assert_eq!(
        actor
            .tick(&rig, root, stationary(), &mut BrokenLayer)
            .unwrap_err(),
        MotionError::InvalidRig
    );
    actor.tick(&rig, root, stationary(), &mut ()).unwrap();
    // Selecting a zero-length helper as the ankle cannot satisfy a plant.
    rig.nodes[3].rest.translation = Vec3::ZERO;
    let mut broken = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    assert_eq!(
        broken.tick(&rig, root, stationary(), &mut ()).unwrap_err(),
        MotionError::InvalidRig
    );
}

fn joint(actor: &CharacterAnimator, rig: &Rig, id: usize) -> glam::Mat4 {
    actor
        .pose()
        .node_global(rig, id, &mut IkWorkspace::default())
        .unwrap()
}

const ADAPT: MotionAdaptation = MotionAdaptation {
    terrain: 1.,
    stride: 1.,
    orientation: 1.,
    slope: 1.,
};

fn rotated_parent(rig: &mut Rig) {
    rig.nodes[0].parent = Some(rig.nodes.len());
    rig.nodes.push(Node {
        name: None,
        parent: None,
        rest: Transform {
            rotation: Quat::from_rotation_z(0.8),
            translation: Vec3::X * 0.2,
            ..Transform::IDENTITY
        },
    });
}

#[wasm_bindgen_test(unsupported = test)]
fn unloading_boot_does_not_chase_a_gap_between_steps() {
    struct Floor(f32);
    impl CharacterHooks for Floor {
        fn floor_height(&mut self, i: usize, _: Vec3) -> Option<f32> {
            Some(if i == 0 { self.0 } else { 0. })
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut frames = [MotionFrame {
        contacts: Some([1., 1.]),
        ..airborne(Vec3::Y * 0.9)
    }; 12];
    for frame in &mut frames[6..] {
        frame.contacts = Some([0., 1.]);
    }
    actor.play(&action(&frames)).unwrap();
    // The toe passes over a gap just as it unloads. The motion is level
    // and the next step is flush with the old one.
    for i in 0..frames.len() {
        let mut floor = Floor(if i == 6 { -0.18 } else { 0. });
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut floor)
            .unwrap();
        let ball = joint(&actor, &rig, 3).transform_point3(feet()[0].sole[1]);
        assert!(
            ball.y > -0.02 && ball.y >= floor.0 - 1e-5,
            "tick {i}: {ball:?}"
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn descending_step_settles_once_and_recovers_without_root_or_feedback_motion() {
    struct Steps(f32);
    impl CharacterHooks for Steps {
        fn floor_height(&mut self, i: usize, _: Vec3) -> Option<f32> {
            Some(if i == 0 { self.0 } else { 0. })
        }
    }
    let mut rig = rig();
    rotated_parent(&mut rig);
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut floor = Steps(0.);
    let root = MotionRoot::default();
    let mut last = 0.9;
    for i in 0..60 {
        floor.0 = if (5..25).contains(&i) { -0.15 } else { 0. };
        let step = actor.tick(&rig, root, stationary(), &mut floor).unwrap();
        assert_eq!(step.root, root);
        assert!((step.hip.y - 0.9).abs() < 1e-5 && actor.feedback[13].abs() < 1e-4);
        let y = joint(&actor, &rig, 0).w_axis.y;
        assert!((y - last).abs() < 0.03);
        if i == 5 {
            assert!(y < last && y > 0.85);
        }
        if i == 24 {
            // Leave some flexion without crouching more than half the step.
            assert!((0.825..0.845).contains(&y));
            for (id, height) in [(3, -0.15), (6, 0.)] {
                let sole = joint(&actor, &rig, id).transform_point3(feet()[0].sole[0]);
                assert!((sole.y - height).abs() < 0.001, "{sole:?}");
            }
            let [hip, knee, ankle] = [1, 2, 3].map(|id| joint(&actor, &rig, id).w_axis.truncate());
            assert!((knee - hip).angle_between(ankle - knee) > 0.15);
        }
        if i == 25 {
            assert!(y > last && y < 0.87);
        }
        last = y;
    }
    assert!((last - 0.9).abs() < 0.001);
    for _ in 0..10 {
        actor
            .tick(&rig, root, stationary(), &mut Steps(-0.15))
            .unwrap();
    }
    actor.reset();
    actor.tick(&rig, root, stationary(), &mut ()).unwrap();
    assert!((joint(&actor, &rig, 0).w_axis.y - 0.9).abs() < 1e-5);
}

#[wasm_bindgen_test(unsupported = test)]
fn lifted_toe_clears_riser_before_crossing_only_during_swing_travel() {
    struct Stairs;
    impl CharacterHooks for Stairs {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            if p.z > 0.30 {
                None
            } else {
                // Only the outside edge of the left shoe crosses this
                // step. Looking along the opposite edge misses it.
                Some(if p.z >= 0.20 && p.x < -0.12 { 0.13 } else { 0. })
            }
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    for (travel, contact) in [(0.02, 0.), (0., 0.), (0.02, 1.)] {
        let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
        actor.set_adaptation(ADAPT);
        let mut frames = [MotionFrame {
            contacts: Some([contact; 2]),
            ..airborne(Vec3::Y * 0.96)
        }; 10];
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.root.pos.z = (i as f32 - 7.) * travel;
        }
        actor.play(&action(&frames)).unwrap();
        let mut root = frames[0].root;
        for _ in 0..frames.len() {
            root = actor
                .tick(&rig, root, stationary(), &mut Stairs)
                .unwrap()
                .root;
        }
        let toe = root.pos + joint(&actor, &rig, 3).transform_point3(feet()[0].sole[2]);
        assert!(toe.z < 0.20);
        if travel > 0. && contact == 0. {
            assert!(toe.y >= 0.13, "{toe:?}");
            let other = joint(&actor, &rig, 6).transform_point3(feet()[1].sole[2]);
            assert!(
                other.y < 0.09,
                "right boot lifted over flat ground: {other:?}"
            );
        } else {
            assert!(toe.y < 0.09, "{toe:?}");
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn shoe_follows_plane_under_rotated_ancestors_but_not_a_ledge() {
    struct Surface(bool);
    impl CharacterHooks for Surface {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(if self.0 {
                if p.z > 0.05 { 0.12 } else { 0. }
            } else {
                0.16 * p.x + 0.23 * p.z
            })
        }
    }
    let mut rig = rig();
    rotated_parent(&mut rig);
    let mut shoes = feet();
    let twist = Quat::from_rotation_y(0.7);
    rig.nodes[3].parent = Some(rig.nodes.len());
    rig.nodes.push(Node {
        name: None,
        parent: Some(2),
        rest: Transform {
            rotation: twist,
            ..rig.nodes[3].rest
        },
    });
    rig.nodes[3].rest.translation = Vec3::ZERO;
    shoes[0].ankle_from_shoe = twist.inverse();
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, shoes).unwrap();
    actor.set_adaptation(ADAPT);
    for ledge in [false, true] {
        actor.reset();
        let mut up = Vec3::Y;
        for tick in 0..60 {
            actor
                .tick(
                    &rig,
                    MotionRoot::default(),
                    stationary(),
                    &mut Surface(ledge),
                )
                .unwrap();
            let ankle = joint(&actor, &rig, 3);
            let normal = ankle.transform_vector3(Vec3::Y);
            assert!(normal.angle_between(up) < 0.07);
            up = normal;
            if ledge {
                assert!(up.abs_diff_eq(Vec3::Y, 1e-5));
                continue;
            }
            // While tilt catches up, even the uphill corner must clear the
            // actual plane. Once settled, all four corners must touch it.
            for z in [-0.05, 0.1] {
                for x in [-0.04, 0.04] {
                    let p = ankle.transform_point3(twist.inverse() * Vec3::new(x, -0.1, z));
                    let gap = p.y - Surface(false).floor_height(0, p).unwrap();
                    assert!(gap >= -0.00001, "tick {tick}: {gap}");
                    if tick == 59 {
                        assert!(gap < 0.001);
                    }
                }
            }
        }
        if !ledge {
            assert!(up.abs_diff_eq(Vec3::new(-0.16, 1., -0.23).normalize(), 1e-5));
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn swing_tracks_speed_and_strafe_without_moving_the_other_plant() {
    let mut rig = rig();
    rig.nodes[6].rest.translation = Vec3::new(0., -0.34, -0.04);
    let db = database(1, 0, |_, _, _| {});
    let mut frames = [MotionFrame {
        contacts: Some([1., 0.]),
        ..airborne(Vec3::Y * 0.9)
    }; 2];
    frames[1].root.pos.z = 0.02;
    let take = action(&frames);
    for travel in [
        Vec3::Z * 0.03,
        Vec3::Z * 0.01,
        Vec3::X * 0.02,
        Vec3::NEG_X * 0.02,
    ] {
        let run = |settings| {
            let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
            actor.set_adaptation(settings);
            actor.play(&take).unwrap();
            actor
                .tick(&rig, MotionRoot::default(), stationary(), &mut ())
                .unwrap();
            let root = MotionRoot {
                pos: travel,
                yaw: 0.,
            };
            let step = actor
                .tick(
                    &rig,
                    MotionRoot::default(),
                    stationary(),
                    &mut Floor {
                        root,
                        height: Some(0.),
                    },
                )
                .unwrap();
            assert_eq!(step.root, root);
            let planted = travel + joint(&actor, &rig, 3).w_axis.truncate();
            assert!(planted.abs_diff_eq(Vec3::new(-0.1, 0.1, 0.), 0.001));
            let swing =
                joint(&actor, &rig, 6).w_axis.truncate() - joint(&actor, &rig, 4).w_axis.truncate();
            swing.with_y(0.)
        };
        let target = travel * 8.;
        let base = run(MotionAdaptation::default());
        let adapted = run(ADAPT);
        assert!(adapted.distance(target) < base.distance(target));
        assert!(adapted.length() <= 0.217 && adapted.angle_between(Vec3::Z) < 0.61);
        assert!(
            run(MotionAdaptation {
                terrain: f32::NAN,
                stride: f32::INFINITY,
                orientation: -1.,
                slope: f32::NEG_INFINITY
            })
            .abs_diff_eq(base, 1e-6)
        );
        assert!(
            run(MotionAdaptation {
                stride: 2.,
                orientation: 2.,
                ..ADAPT
            })
            .abs_diff_eq(adapted, 1e-6)
        );
    }
}

#[derive(Default)]
struct Warp {
    target: Option<MotionRoot>,
    calls: Vec<usize>,
    resolved: usize,
    wall: Option<f32>,
}
impl CharacterHooks for Warp {
    fn warp_target(&mut self, _: MotionRoot, frame: usize) -> Option<MotionWarpTarget> {
        self.calls.push(frame);
        self.target.map(|root| MotionWarpTarget { root })
    }
    fn resolve(&mut self, _: MotionRoot, step: &MotionStep) -> MotionRoot {
        self.resolved += 1;
        let mut root = step.root;
        if let Some(wall) = self.wall {
            root.pos.x = root.pos.x.min(wall);
        }
        root
    }
    fn floor_height(&mut self, _: usize, _: Vec3) -> Option<f32> {
        panic!("floor query in suspension")
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn turning_warp_rotates_about_predicted_endpoint_and_tracks_changes() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut frames = [airborne(Vec3::Y); 4];
    frames[1].root.pos = Vec3::Z;
    frames[1].root.yaw = PI / 2.;
    frames[2].root.pos = Vec3::Z + Vec3::X;
    frames[2].root.yaw = PI / 2.;
    frames[3].root = frames[2].root;
    frames[3].root.pos.x += 1.;
    let take = action(&frames)
        .with_warp_window(MotionWarpWindow { start: 0, end: 2 })
        .unwrap();
    actor.play(&take).unwrap();
    let mut root = MotionRoot {
        pos: Vec3::ZERO,
        yaw: TAU,
    };
    let mut hooks = Warp {
        target: Some(MotionRoot {
            pos: Vec3::new(3., 2., 1.),
            yaw: -PI,
        }),
        ..Default::default()
    };
    root = actor
        .tick(&rig, root, stationary(), &mut hooks)
        .unwrap()
        .root;
    root = actor
        .tick(&rig, root, stationary(), &mut hooks)
        .unwrap()
        .root;
    // With half of the error removed the remaining metre along +Z
    // must now end at (2,1,1), facing 135 degrees.
    assert!((root.pos + root.rotation() * Vec3::Z).abs_diff_eq(Vec3::new(2., 1., 1.), 1e-5));
    assert!((root.yaw - TAU - 0.75 * PI).abs() < 1e-5);
    let target = MotionRoot {
        pos: Vec3::new(4., 3., 2.),
        yaw: -PI + 0.2,
    };
    hooks.target = Some(target);
    root = actor
        .tick(&rig, root, stationary(), &mut hooks)
        .unwrap()
        .root;
    assert_eq!(root.pos, target.pos);
    assert!((root.yaw - TAU - PI - 0.2).abs() < 1e-5);
    let after = actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
    assert!(
        after
            .root
            .pos
            .abs_diff_eq(target.pos + target.rotation() * Vec3::Z, 1e-5)
    );
    assert_eq!(hooks.calls, [1, 2]);
    assert_eq!(hooks.resolved, 4);
}

#[wasm_bindgen_test(unsupported = test)]
fn stationary_warp_replans_after_collision_and_obeys_final_clamp() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let take = action(&[airborne(Vec3::Y); 6])
        .with_warp_window(MotionWarpWindow { start: 1, end: 5 })
        .unwrap();
    let mut root = MotionRoot::default();
    actor.tick(&rig, root, stationary(), &mut ()).unwrap();
    actor.play(&take).unwrap();
    let mut hooks = Warp {
        target: Some(MotionRoot {
            pos: Vec3::X,
            yaw: 0.,
        }),
        ..Default::default()
    };
    // The wall holds the actor at x=0.25 at mid-window. Of the
    // remaining 75 cm, the next tick consumes 68.75 percent.
    for (x, wall) in [
        (0., None),
        (0.15625, None),
        (0.25, Some(0.25)),
        (0.765625, None),
        (0.8, Some(0.8)),
    ] {
        hooks.wall = wall;
        root = actor
            .tick(&rig, root, stationary(), &mut hooks)
            .unwrap()
            .root;
        assert!(root.pos.abs_diff_eq(Vec3::X * x, 1e-6));
    }
    assert_eq!(hooks.calls, [2, 3, 4, 5]);
    assert_eq!(hooks.resolved, 5);
}

#[wasm_bindgen_test(unsupported = test)]
fn skipped_targets_and_interrupted_windows_leave_no_pending_motion() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut frames = [airborne(Vec3::Y); 5];
    for (i, f) in frames.iter_mut().enumerate() {
        f.root.pos.z = i as f32 * 0.1;
    }
    let take = action(&frames)
        .with_warp_window(MotionWarpWindow { start: 0, end: 4 })
        .unwrap();
    let mut root = MotionRoot::default();
    actor.tick(&rig, root, stationary(), &mut ()).unwrap();
    actor.play(&take).unwrap();
    let mut hooks = Warp::default();
    for yaw in [None, Some(f32::NAN)] {
        hooks.target = yaw.map(|yaw| MotionRoot { pos: Vec3::X, yaw });
        let step = actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
        assert!(step.root.pos.abs_diff_eq(root.pos + Vec3::Z * 0.1, 1e-6));
        root = step.root;
    }
    hooks.target = Some(MotionRoot {
        pos: Vec3::X,
        yaw: 0.,
    });
    root = actor
        .tick(&rig, root, stationary(), &mut hooks)
        .unwrap()
        .root;
    assert!(root.pos.x > 0.);
    actor.play(&action(&[airborne(Vec3::Y); 3])).unwrap();
    assert_eq!(
        actor
            .tick(&rig, root, stationary(), &mut hooks)
            .unwrap()
            .root,
        root
    );
    for reset in [false, true] {
        actor.play(&take).unwrap();
        root = actor
            .tick(&rig, root, stationary(), &mut hooks)
            .unwrap()
            .root;
        if reset {
            actor.reset();
        } else {
            actor.cancel_action();
        }
        let step = actor.tick(&rig, root, stationary(), &mut ()).unwrap();
        assert!(matches!(step.source, MotionSource::Locomotion(_)));
        if reset {
            assert_eq!(step.root, root);
        }
        root = step.root;
    }
    assert_eq!(hooks.calls, [1, 2, 3, 1, 1]);
}

#[wasm_bindgen_test(unsupported = test)]
fn windows_belong_only_to_valid_action_intervals() {
    let take = action(
        &[MotionFrame {
            contacts: Some([1.; 2]),
            ..airborne(Vec3::Y)
        }; 40],
    );
    for (start, end) in [(2, 2), (3, 2), (0, 40)] {
        assert!(matches!(
            take.clone()
                .with_warp_window(MotionWarpWindow { start, end }),
            Err(MotionError::InvalidTake)
        ));
    }
    let windowed = take
        .with_warp_window(MotionWarpWindow { start: 0, end: 39 })
        .unwrap();
    assert_eq!(
        MotionDatabase::bake(&rig(), &JOINTS, feet(), &[windowed]),
        Err(MotionError::InvalidTake)
    );
}

// Anticipated contact draws a low swing down. Empty space beyond the toe
// must not turn that correction into a lift or delay landing.
#[wasm_bindgen_test(unsupported = test)]
fn missing_riser_probes_preserve_landing() {
    struct Edge;
    impl CharacterHooks for Edge {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            (p.z < 0.1).then_some(0.)
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y * 0.955)
    }; 5];
    frames[4].contacts = Some([1.; 2]);
    for (i, frame) in frames.iter_mut().enumerate() {
        frame.root.pos.z = i as f32 * 0.02;
    }
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(MotionAdaptation {
        terrain: 1.,
        ..Default::default()
    });
    actor.play(&action(&frames)).unwrap();
    let mut root = MotionRoot::default();
    for _ in 0..4 {
        root = actor
            .tick(&rig, root, stationary(), &mut Edge)
            .unwrap()
            .root;
    }
    let heel = joint(&actor, &rig, 3).transform_point3(feet()[0].sole[0]);
    assert!(heel.y < 0.015, "{heel:?}");
}

// Interrupt a turn before it settles, including opposite sides of the
// quaternion seam. At each cut the displayed angular step must continue.
#[wasm_bindgen_test(unsupported = test)]
fn repeated_half_turn_cuts_preserve_displayed_spin() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut prior = Quat::IDENTITY;
    let mut spin = Quat::IDENTITY;
    for (degrees, ticks) in [
        (0f32, 4),
        (179., 1),
        (-179., 2),
        (180., 4),
        (181., 7),
        (-181., 30),
    ] {
        let mut rotations = [Quat::IDENTITY; 31 * 7];
        for (i, joints) in rotations.chunks_exact_mut(7).enumerate() {
            joints[0] = Quat::from_rotation_y(degrees.to_radians() + 0.01 * i as f32);
        }
        actor
            .play(&MotionTake::new(&[airborne(Vec3::Y); 31], &rotations).unwrap())
            .unwrap();
        for i in 0..ticks {
            actor
                .tick(&rig, MotionRoot::default(), stationary(), &mut ())
                .unwrap();
            let now = actor.pose().nodes[0].rotation;
            let delta = now * prior.inverse();
            if i == 0 && degrees != 0. {
                assert!((delta * Vec3::Z).abs_diff_eq(spin * Vec3::Z, 1e-5));
            }
            spin = delta;
            prior = now;
        }
    }
    assert!((prior * Vec3::Z).abs_diff_eq(
        Quat::from_rotation_y((-181f32).to_radians() + 0.30) * Vec3::Z,
        0.005
    ));
}

#[wasm_bindgen_test(unsupported = test)]
fn planted_toe_pivots_on_the_only_edge_touching_a_step() {
    struct Step;
    impl CharacterHooks for Step {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(if p.x < -0.12 && p.z > 0.12 { 0.07 } else { 0. })
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, i, r| {
        r.contacts.fill(1.);
        r.rotations[3] = Quat::from_rotation_y(i as f32 * 0.08);
    });
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let boot = feet()[0];
    let corner = boot.sole[2] - Vec3::X * boot.half_width;
    for _ in 0..8 {
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut Step)
            .unwrap();
        // Only this corner touches the step. Turning around the toe's
        // centre would pull the corner along the lip.
        let toe = joint(&actor, &rig, 3).transform_point3(corner);
        assert!(
            toe.distance(Vec3::new(-0.14, 0.07, 0.14)) < 0.001,
            "toe at {toe:?}"
        );
    }
    assert!(joint(&actor, &rig, 3).transform_vector3(Vec3::Z).x > 0.4);
    let heel = joint(&actor, &rig, 6).transform_point3(feet()[1].sole[0]);
    assert!(heel.y.abs() < 0.001, "opposite heel at {heel:?}");
}

#[wasm_bindgen_test(unsupported = test)]
fn planted_foot_samples_support_at_held_anchor_across_step_or_void() {
    struct StepOrVoid {
        root: MotionRoot,
        missing: bool,
    }
    impl CharacterHooks for StepOrVoid {
        fn resolve(&mut self, _: MotionRoot, _: &MotionStep) -> MotionRoot {
            self.root
        }
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            // Left foot plants at x = -0.10. Shifting root +0.12 moves the
            // animated ankle to x = +0.02 (past the step/void edge at x = -0.02),
            // while the held sole remains squarely on the lower terrace.
            if p.x >= -0.02 {
                (!self.missing).then_some(0.13)
            } else {
                Some(0.)
            }
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    for missing in [false, true] {
        let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
        actor.set_adaptation(ADAPT);
        let mut hooks = StepOrVoid {
            root: MotionRoot::default(),
            missing,
        };
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
            .unwrap();
        let planted_before = joint(&actor, &rig, 3).transform_point3(feet()[0].sole[0]);
        hooks.root = MotionRoot {
            pos: Vec3::new(0.12, 0., 0.),
            yaw: 0.,
        };
        for _ in 0..3 {
            actor
                .tick(&rig, hooks.root, stationary(), &mut hooks)
                .unwrap();
        }
        let planted_after =
            hooks.root.pos + joint(&actor, &rig, 3).transform_point3(feet()[0].sole[0]);
        assert!(
            (planted_after.x - planted_before.x).abs() < 0.01,
            "missing={missing}: expected planted sole to stay anchored, before={planted_before:?} after={planted_after:?}"
        );
        assert!(
            planted_after.y.abs() < 0.015,
            "missing={missing}: expected planted sole to stay on lower surface, after={planted_after:?}"
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn uphill_rolling_contact_pivots_around_plane_relative_support_point() {
    struct Uphill {
        root: MotionRoot,
    }
    impl CharacterHooks for Uphill {
        fn resolve(&mut self, _: MotionRoot, _: &MotionStep) -> MotionRoot {
            self.root
        }
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(0.30 * p.z)
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    // 0.1 rad forward ankle pitch on a 30% uphill slope puts the ball in
    // plane contact while the heel sits lowest in world Y.
    let mut frames = [MotionFrame {
        contacts: Some([1.; 2]),
        ..airborne(Vec3::Y * 0.9)
    }; 6];
    for (i, f) in frames.iter_mut().enumerate() {
        f.root.yaw = 0.04 * i as f32;
    }
    let mut rotations = [Quat::IDENTITY; 6 * 7];
    for joints in rotations.chunks_exact_mut(7) {
        joints[3] = Quat::from_rotation_x(0.1);
        joints[6] = Quat::from_rotation_x(0.1);
    }
    let take = MotionTake::new(&frames, &rotations).unwrap();
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(MotionAdaptation {
        terrain: 1.,
        slope: 1.,
        ..Default::default()
    });
    actor.play(&take).unwrap();
    let mut hooks = Uphill {
        root: MotionRoot::default(),
    };
    actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
        .unwrap();
    let ball_world = |actor: &CharacterAnimator, root: MotionRoot| {
        let local = joint(actor, &rig, 3).transform_point3(feet()[0].sole[1]);
        root.pos + root.rotation() * local
    };
    let initial = ball_world(&actor, hooks.root);
    for i in 1..=5 {
        hooks.root.yaw = 0.04 * i as f32;
        actor
            .tick(&rig, hooks.root, stationary(), &mut hooks)
            .unwrap();
    }
    let final_ball = ball_world(&actor, hooks.root);
    assert!(
        (final_ball - initial).with_y(0.).length() < 0.005,
        "uphill ball drifted during 0.2 rad yaw turn: initial={initial:?} final={final_ball:?}"
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn nonfinite_slope_and_riser_probes_fail_and_reset_cleanly() {
    struct BadProbe {
        nan_offset_probe: bool,
        calls: usize,
    }
    impl CharacterHooks for BadProbe {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            self.calls += 1;
            if self.nan_offset_probe && (p.z.abs() > 0.01 || (p.x.abs() - 0.1).abs() > 0.01) {
                Some(f32::NAN)
            } else {
                Some(0.)
            }
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    // Case 1: nonfinite slope probe after contact is established.
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut hooks = BadProbe {
        nan_offset_probe: false,
        calls: 0,
    };
    actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
        .unwrap();
    hooks.nan_offset_probe = true;
    assert_eq!(
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
            .unwrap_err(),
        MotionError::InvalidInput
    );
    hooks.nan_offset_probe = false;
    actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
        .unwrap();

    // Case 2: nonfinite riser probe during swing travel after contact.
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(MotionAdaptation {
        terrain: 1.,
        ..Default::default()
    });
    let mut frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y * 0.96)
    }; 3];
    frames[0].contacts = Some([1.; 2]);
    frames[1].root.pos.z = 0.02;
    frames[2].root.pos.z = 0.04;
    actor.play(&action(&frames)).unwrap();
    let mut hooks = BadProbe {
        nan_offset_probe: false,
        calls: 0,
    };
    let root = actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
        .unwrap()
        .root;
    hooks.nan_offset_probe = true;
    assert_eq!(
        actor
            .tick(&rig, root, stationary(), &mut hooks)
            .unwrap_err(),
        MotionError::InvalidInput
    );
    hooks.nan_offset_probe = false;
    actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut hooks)
        .unwrap();
}

// Cross a sloping approach, then a raised flagstone. The ankle starts
// 6 cm above the lower path, so clearance requires anticipating the stone.
#[wasm_bindgen_test(unsupported = test)]
fn swing_levels_gradually_and_clears_a_flagstone() {
    struct Path;
    impl CharacterHooks for Path {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(if p.z >= 0.5 { 0.13 } else { 0.25 * p.z.min(0.) })
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(MotionAdaptation {
        terrain: 1.,
        slope: 1.,
        ..Default::default()
    });
    let mut frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y * 0.96)
    }; 130];
    for (i, frame) in frames.iter_mut().enumerate() {
        frame.root.pos.z = (i as f32 - 60.) * 0.01;
    }
    actor.play(&action(&frames)).unwrap();
    let mut root = frames[0].root;
    let mut up = Vec3::Y;
    let mut height = 0.16;
    for i in 0..frames.len() {
        root = actor
            .tick(&rig, root, stationary(), &mut Path)
            .unwrap()
            .root;
        let ankle = joint(&actor, &rig, 3);
        let normal = ankle.transform_vector3(Vec3::Y);
        assert!(normal.angle_between(up) < 0.06, "tilt at {i}");
        assert!((ankle.w_axis.y - height).abs() < 0.03, "lift at {i}");
        up = normal;
        height = ankle.w_axis.y;
        if i == 45 {
            assert!(up.abs_diff_eq(Vec3::new(0., 1., -0.25).normalize(), 0.001));
        }
        if i == 95 {
            assert!(up.abs_diff_eq(Vec3::Y, 0.001));
        }
        for point in feet()[0].sole {
            let p = root.pos + ankle.transform_point3(point);
            assert!(
                p.y >= Path.floor_height(0, p).unwrap() - 0.00001,
                "tick {i}: {p:?}"
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn jitter_is_filtered_while_sustained_travel_turns_and_lengthens_swing() {
    let mut rig = rig();
    rig.nodes[6].rest.translation = Vec3::new(0., -0.34, -0.04);
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(MotionAdaptation {
        stride: 1.,
        orientation: 1.,
        ..Default::default()
    });
    let mut frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y * 0.9)
    }; 96];
    for i in 1..frames.len() {
        let noise = if i % 2 == 0 { 1. } else { -1. };
        frames[i].root.pos =
            frames[i - 1].root.pos + Vec3::Z * 0.02 + Vec3::new(0.005, 0., 0.008) * noise;
    }
    actor.play(&action(&frames)).unwrap();
    let mut root = MotionRoot::default();
    let mut previous = Vec3::ZERO;
    for i in 0..frames.len() {
        let noise = if i % 2 == 0 { -1. } else { 1. };
        let mean = if i < 48 {
            Vec3::Z * 0.02
        } else {
            Vec3::new(0.01, 0., 0.029)
        };
        let mut floor = Floor {
            root,
            height: Some(0.),
        };
        floor.root.pos += mean + Vec3::new(0.007, 0., 0.008) * noise;
        root = actor
            .tick(&rig, root, stationary(), &mut floor)
            .unwrap()
            .root;
        let swing = (joint(&actor, &rig, 6).w_axis - joint(&actor, &rig, 4).w_axis)
            .truncate()
            .with_y(0.);
        // Measure both steady portions independently of the change in intent.
        if (25..48).contains(&i) || i > 84 {
            assert!(
                swing.distance(previous) < 0.025,
                "tick {i}: {previous:?} -> {swing:?}"
            );
            if i < 48 {
                assert!(swing.distance(Vec3::Z * 0.16) < 0.015);
            } else {
                assert!(
                    swing.length() > 0.20 && swing.angle_between(mean) < 0.08,
                    "{swing:?}"
                );
            }
        }
        previous = swing;
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn a_nearly_straight_locked_leg_keeps_forward_flexion_and_settles() {
    struct Lock {
        root: MotionRoot,
        jitter: f32,
    }
    impl CharacterHooks for Lock {
        fn resolve(&mut self, _: MotionRoot, _: &MotionStep) -> MotionRoot {
            self.root
        }
        fn floor_height(&mut self, _: usize, _: Vec3) -> Option<f32> {
            Some(0.)
        }
        fn layers(&mut self, _: &Rig, pose: &mut Pose, _: &MotionStep) {
            self.jitter = -self.jitter;
            pose.nodes[2].translation.x = self.jitter;
            pose.nodes[3].translation.x = -self.jitter;
        }
    }
    let mut rig = rig();
    rig.nodes[2].rest.translation.z = 0.002;
    rig.nodes[3].rest.translation.z = -0.002;
    let mut shoes = feet();
    shoes[0].leg.max_reach = 1.;
    let db = database(1, 0, |_, _, r| r.contacts.fill(1.));
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, shoes).unwrap();
    actor.set_adaptation(MotionAdaptation {
        terrain: 1.,
        ..Default::default()
    });
    let mut floor = Lock {
        root: MotionRoot::default(),
        jitter: 0.003,
    };
    let mut root = floor.root;
    let mut last: Option<f32> = None;
    for i in 0..55 {
        // A lateral correction loads a locked leg at full extension.
        floor.root.pos.x = ((i as f32 - 5.) * 0.02).clamp(0., 0.19);
        root = actor
            .tick(&rig, root, stationary(), &mut floor)
            .unwrap()
            .root;
        let [hip, knee, ankle] = [1, 2, 3].map(|id| joint(&actor, &rig, id).w_axis.truncate());
        let bend = knee - hip.lerp(ankle, 0.5);
        assert!(bend.z > 0.035 && bend.x.abs() < 0.002, "tick {i}: {bend:?}");
        if let Some(z) = last {
            assert!((bend.z - z).abs() < 0.015, "tick {i}: {bend:?}");
        }
        last = Some(bend.z);
        if i > 45 {
            let heel = root.pos + joint(&actor, &rig, 3).transform_point3(shoes[0].sole[0]);
            assert!(
                heel.abs_diff_eq(Vec3::new(-0.1, 0., -0.05), 0.0001),
                "{heel:?}"
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn reset_and_airborne_samples_discard_travel_tilt_and_riser_history() {
    struct Ramp {
        root: MotionRoot,
        obstacle: bool,
    }
    impl CharacterHooks for Ramp {
        fn resolve(&mut self, _: MotionRoot, _: &MotionStep) -> MotionRoot {
            self.root
        }
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            let z = p.z - self.root.pos.z;
            Some(if !self.obstacle {
                0.
            } else if z > 0.39 {
                0.19
            } else {
                0.16 * (z - 0.16)
            })
        }
    }
    let mut rig = rig();
    rig.nodes[6].rest.translation = Vec3::new(0., -0.34, -0.04);
    let db = database(1, 0, |_, _, _| {});
    for reset in [false, true] {
        let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
        actor.set_adaptation(ADAPT);
        let mut frames = [MotionFrame {
            contacts: Some([0.; 2]),
            ..airborne(Vec3::Y * 0.9)
        }; 25];
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.root.pos.z = i as f32 * 0.02;
        }
        frames[23].contacts = None;
        actor.play(&action(&frames)).unwrap();
        let mut hooks = Ramp {
            root: MotionRoot::default(),
            obstacle: true,
        };
        let mut root = hooks.root;
        for _ in 0..22 {
            hooks.root.pos += Vec3::new(0.01, 0., 0.028);
            root = actor
                .tick(&rig, root, stationary(), &mut hooks)
                .unwrap()
                .root;
        }
        let before = joint(&actor, &rig, 6);
        assert!(before.w_axis.y > 0.20 && before.w_axis.x > 0.14 && before.y_axis.z < -0.1);
        hooks.obstacle = false;
        hooks.root.pos += Vec3::Z * 0.02;
        root = actor
            .tick(&rig, root, stationary(), &mut hooks)
            .unwrap()
            .root;
        // Losing a probe alone must not drop the shoe in one tick.
        let after = joint(&actor, &rig, 6);
        assert!((before.w_axis.y - after.w_axis.y).abs() < 0.025);
        if reset {
            actor.reset();
            actor.play(&action(&frames)).unwrap();
            actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
        } else {
            let step = actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
            assert!(step.contacts.is_none());
        }
        hooks.root.pos += Vec3::Z * 0.02;
        actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
        let ankle = joint(&actor, &rig, 6);
        assert!(ankle.transform_vector3(Vec3::Y).abs_diff_eq(Vec3::Y, 1e-5));
        assert!(
            ankle
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::new(0.1, 0.16, 0.16), 1e-5),
            "{reset}: {ankle:?}"
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn a_wide_plant_unwinds_before_flight() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    // Advance the hips 16 cm over the grounded boots, then leave
    // four unloaded ticks to recover the stride before takeoff.
    let mut frames = [airborne(Vec3::Y * 0.9); 10];
    for (i, frame) in frames[..9].iter_mut().enumerate() {
        frame.contacts = Some([if i < 5 { 1. } else { 0. }; 2]);
    }
    actor.play(&action(&frames)).unwrap();
    let mut floor = Floor {
        root: MotionRoot::default(),
        height: Some(0.),
    };
    let mut previous = 0.;
    for i in 0..frames.len() {
        floor.root.pos.z = 0.04 * i.min(4) as f32;
        actor
            .tick(&rig, floor.root, stationary(), &mut floor)
            .unwrap();
        let z = floor.root.pos.z + joint(&actor, &rig, 3).w_axis.z;
        if i < 5 {
            assert!(z.abs() < 0.001, "plant slipped at {i}: {z}");
        }
        assert!(
            (z - previous).abs() < 0.06,
            "takeoff snap at {i}: {previous} -> {z}"
        );
        previous = z;
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn running_swing_clears_each_edge_and_eases_back_down() {
    struct Step;
    impl CharacterHooks for Step {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(if (0.5..0.9).contains(&p.z) { 0.13 } else { 0. })
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y * 0.96)
    }; 55];
    for (i, f) in frames.iter_mut().enumerate() {
        f.root.pos.z = i as f32 * 0.04;
    }
    actor.play(&action(&frames)).unwrap();
    let mut root = MotionRoot::default();
    let mut previous = 0.16;
    for i in 0..frames.len() {
        root = actor
            .tick(&rig, root, stationary(), &mut Step)
            .unwrap()
            .root;
        let ankle = joint(&actor, &rig, 3);
        let height = ankle.w_axis.y;
        assert!(
            (height - previous).abs() < 0.03,
            "tick {i}: {previous} -> {height}"
        );
        previous = height;
        for point in feet()[0].sole {
            let p = root.pos + ankle.transform_point3(point);
            assert!(
                p.y >= Step.floor_height(0, p).unwrap() - 1e-5,
                "tick {i}: {p:?}"
            );
        }
        if i == 8 {
            // Toe is still short of the step.
            assert!((0.19..0.23).contains(&height), "{height}");
        }
    }
    assert!((previous - 0.16).abs() < 0.002);
}

#[wasm_bindgen_test(unsupported = test)]
fn planting_short_of_a_step_releases_anticipation() {
    struct Step;
    impl CharacterHooks for Step {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(if p.z >= 0.4 { 0.15 } else { 0. })
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y * 0.96)
    }; 26];
    for (i, f) in frames.iter_mut().enumerate() {
        f.root.pos.z = i as f32 * 0.01;
        f.contacts = Some([((i as f32 - 16.) / 12.).max(0.); 2]);
    }
    actor.play(&action(&frames)).unwrap();
    let mut root = MotionRoot::default();
    let mut previous = 0.;
    for i in 0..frames.len() {
        root = actor
            .tick(&rig, root, stationary(), &mut Step)
            .unwrap()
            .root;
        let ball = joint(&actor, &rig, 3).transform_point3(feet()[0].sole[1]);
        if i == 16 {
            assert!(ball.y > 0.14, "{ball:?}");
        } else if i > 16 {
            assert!(
                (previous - ball.y).abs() < 0.04,
                "tick {i}: {previous} -> {ball:?}"
            );
        }
        if i >= 24 {
            assert!(ball.y.abs() < 1e-5, "tick {i}: planted at {ball:?}");
        }
        previous = ball.y;
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn straight_leg_keeps_its_bend_across_vertical_shoe_pitch() {
    let mut rig = rig();
    rig.nodes[2].rest.translation.z = 0.;
    rig.nodes[3].rest.translation.z = 0.;
    let mut shoes = feet();
    shoes[0].leg.max_reach = 1.;
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, shoes).unwrap();
    actor.set_adaptation(MotionAdaptation {
        stride: 1.,
        ..Default::default()
    });
    let frames = [MotionFrame {
        contacts: Some([0.; 2]),
        ..airborne(Vec3::Y)
    }; 2];
    let mut rotations = [Quat::IDENTITY; 14];
    rotations[3] = Quat::from_rotation_x(89.9f32.to_radians());
    rotations[10] = Quat::from_rotation_x(90.1f32.to_radians());
    actor
        .play(&MotionTake::new(&frames, &rotations).unwrap())
        .unwrap();
    let [before, after] = frames.map(|_| {
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut ())
            .unwrap();
        joint(&actor, &rig, 2).w_axis.truncate()
    });
    assert!(
        before.z > 0.04 && after.distance(before) < 0.001,
        "{before:?} -> {after:?}"
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn overflowing_lateral_slope_is_rejected() {
    struct Extreme;
    impl CharacterHooks for Extreme {
        fn floor_height(&mut self, _: usize, p: Vec3) -> Option<f32> {
            Some(if p.x < -0.12 {
                f32::MIN
            } else if p.x > -0.08 {
                f32::MAX
            } else {
                0.
            })
        }
    }
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    assert_eq!(
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut Extreme)
            .unwrap_err(),
        MotionError::InvalidInput
    );
}

#[wasm_bindgen_test(unsupported = test)]
fn turning_locomotion_carries_heading_local_stride_through_a_search_cut() {
    let mut rig = rig();
    rig.nodes[6].rest.translation = Vec3::new(0., -0.34, -0.04);
    let db = database(2, 0, |take, i, row| {
        row.features[0] = take as f32;
        // The incoming take pauses for one tick at the cut.
        let ticks = i.saturating_sub(take);
        row.root.pos.z = ticks as f32 * 0.02;
    });
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(MotionAdaptation {
        stride: 1.,
        orientation: 1.,
        ..Default::default()
    });
    let mut root = MotionRoot::default();
    for i in 0..=12 {
        let mut target = stationary();
        target.future[0].pos = root.pos + root.rotation() * Vec3::X * f32::from(i >= 8);
        let mut next = root;
        if i != 0 && i != 8 {
            next.pos += root.rotation() * Vec3::Z * 0.025;
        }
        next.yaw += 0.16;
        let step = actor
            .tick(
                &rig,
                root,
                target,
                &mut Floor {
                    root: next,
                    height: Some(0.),
                },
            )
            .unwrap();
        root = step.root;
        if i == 8 {
            assert!(step.changed && step.source == MotionSource::Locomotion(49));
        }
        if i >= 5 {
            // Resolved travel is 25% faster. The extra 4 cm should track
            // the incoming heading without lagging behind the turn.
            let swing = (joint(&actor, &rig, 6).w_axis - joint(&actor, &rig, 4).w_axis)
                .truncate()
                .with_y(0.);
            let extension = swing - Vec3::Z * 0.16;
            let heading = Quat::from_rotation_y(-0.16) * Vec3::Z;
            assert!(
                extension.distance(heading * 0.04) < 0.003,
                "tick {i}: {swing:?}"
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn live_intent_ramps_up_and_brakes_faster_than_it_accelerates() {
    let root = MotionRoot::default();
    let mut walk = MotionIntent::new(0.);
    let mut run = MotionIntent::new(0.);
    for _ in 0..10 {
        let before = run.velocity().z;
        let path = run.update(root, Vec3::Z, 2., None);
        walk.update(root, Vec3::new(0., 3., 4.), 0.8, None);
        assert!(run.velocity().z > before && run.velocity().z < 2.);
        assert!(path.next.pos.z > 0. && path.next.pos.z < 2. / 60.);
        assert!(path.future[2].pos.z > path.next.pos.z);
        assert!(walk.velocity().z / 0.8 > run.velocity().z / 2.);
    }
    assert!((1.1..1.5).contains(&run.velocity().z));
    assert!((0.55..0.7).contains(&walk.velocity().z));
    for _ in 0..20 {
        run.update(root, Vec3::ZERO, 2., None);
    }
    assert!(run.velocity().length() < 0.01);
}

#[wasm_bindgen_test(unsupported = test)]
fn reversing_brakes_until_the_pivot_but_strafing_keeps_full_speed() {
    let root = MotionRoot::default();
    let mut pivot = MotionIntent::default();
    let mut strafe = MotionIntent::default();
    let mut ahead = MotionIntent::default();
    for _ in 0..30 {
        pivot.update(root, Vec3::Z, 2., None);
    }
    for _ in 0..30 {
        let before = pivot.velocity().z;
        let path = pivot.update(root, Vec3::NEG_Z, 2., None);
        assert!(pivot.velocity().z >= 0. && pivot.velocity().z < before);
        assert!(path.next.yaw.abs() > 0.);
        let back = strafe.update(root, Vec3::NEG_Z, 2., Some(0.));
        let forward = ahead.update(root, Vec3::Z, 2., None);
        assert_eq!(back.next.yaw, 0.);
        assert_eq!(back.next.pos, -forward.next.pos);
    }
    assert!(pivot.velocity().z < 0.1);
    pivot.update(MotionRoot { yaw: PI, ..root }, Vec3::NEG_Z, 2., None);
    assert!(pivot.velocity().z < 0.);
    pivot.reset(1.);
    let idle = pivot.update(root, Vec3::ZERO, 2., None);
    assert_eq!(idle.next.pos, root.pos);
    assert!((idle.future[2].yaw - 1.).abs() < 1e-6);
}

#[wasm_bindgen_test(unsupported = test)]
fn invalid_live_input_cannot_poison_later_predictions() {
    let mut input = MotionIntent::new(f32::NAN);
    let root = MotionRoot::default();
    for (dir, speed) in [
        (Vec3::NAN, 1.),
        (Vec3::Z, f32::INFINITY),
        (Vec3::X, -1.),
        (Vec3::X, 0.),
    ] {
        let path = input.update(root, dir, speed, Some(f32::NAN));
        for target in std::iter::once(path.next).chain(path.future) {
            assert!(target.finite());
            assert_eq!(target.pos, root.pos);
            assert_eq!(target.yaw, root.yaw);
        }
    }
    input.set_facing(-1.);
    input.set_facing(f32::INFINITY);
    assert!(input.update(root, Vec3::ZERO, 0., None).next.yaw < 0.);
    input.reset(f32::NAN);
    assert_eq!(input.update(root, Vec3::ZERO, 0., None).next, root);
    assert!(input.update(root, Vec3::Z, 1., None).next.pos.z > 0.);
}

#[wasm_bindgen_test(unsupported = test)]
fn lean_tracks_acceleration_in_heading_space_then_settles() {
    // Facing +X makes forward acceleration a pitch, not a lateral bank.
    let mut lean = MotionLean::new();
    let mut from = MotionRoot {
        pos: Vec3::ZERO,
        yaw: PI / 2.,
    };
    let mut to = from;
    to.pos.x += 0.01;
    assert_eq!(lean.advance(from, to), Quat::IDENTITY);
    for i in 1..=60 {
        from = to;
        to.pos.x += 0.01 * (i + 1) as f32;
        let rotation = lean.advance(from, to);
        let up = rotation * Vec3::Y;
        assert!(up.z > 0. && up.x.abs() < 1e-5);
        assert!(rotation.to_scaled_axis().length() <= 0.12);
    }
    assert!((lean.rotation() * Vec3::Y).z > 0.09);
    for _ in 0..90 {
        from = to;
        to.pos.x += 0.61;
        lean.advance(from, to);
    }
    assert!(lean.rotation().to_scaled_axis().length() < 1e-4);
    assert!((lean.advance(to, to) * Vec3::Y).z < 0.);
    lean.reset();
    assert_eq!(lean.rotation(), Quat::IDENTITY);
    assert_eq!(lean.advance(from, to), Quat::IDENTITY);
}

#[wasm_bindgen_test(unsupported = test)]
fn lean_banks_into_lateral_acceleration_and_shortest_yaw_change() {
    let root = MotionRoot::default();
    let mut lean = MotionLean::new();
    lean.advance(root, root);
    let side = MotionRoot {
        pos: Vec3::X * 0.02,
        ..root
    };
    assert!((lean.advance(root, side) * Vec3::Y).x > 0.);
    let left = MotionRoot {
        yaw: PI - 0.02,
        ..root
    };
    let right = MotionRoot {
        yaw: -PI + 0.02,
        ..root
    };
    lean.reset();
    lean.advance(left, left);
    let bank = lean.advance(left, right);
    assert!((bank * Vec3::Y).x > 0.);
    for invalid in [
        MotionRoot {
            pos: Vec3::NAN,
            ..root
        },
        MotionRoot {
            yaw: f32::INFINITY,
            ..root
        },
    ] {
        assert!(lean.advance(root, invalid).is_finite());
        assert!(lean.advance(invalid, root).is_finite());
        assert_eq!(lean.advance(root, side), Quat::IDENTITY);
    }
    // A finite teleport saturates the bounded lean safely and recovers at rest.
    lean.reset();
    lean.advance(root, root);
    let jump = MotionRoot {
        pos: Vec3::new(0., 0., 100.),
        ..root
    };
    let spiked = lean.advance(root, jump);
    assert!(spiked.is_finite() && spiked.to_scaled_axis().length() <= 0.12);
    for _ in 0..120 {
        lean.advance(jump, jump);
    }
    assert!(lean.rotation().to_scaled_axis().length() < 1e-4);
}

#[wasm_bindgen_test(unsupported = test)]
fn lean_weights_compose_in_the_sampled_joint_frame() {
    let mut lean = MotionLean::new();
    let root = MotionRoot::default();
    lean.advance(root, root);
    let tilt = lean.advance(
        root,
        MotionRoot {
            pos: Vec3::Z,
            ..root
        },
    );
    let mut pose = Pose::rest(&rig());
    let base = Quat::from_rotation_y(PI / 2.);
    pose.nodes[1].rotation = base;
    let before = pose.clone();
    for weight in [f32::NAN, f32::INFINITY, 0., -1.] {
        lean.apply(&mut pose, 1, weight);
    }
    lean.apply(&mut pose, usize::MAX, 1.);
    assert_eq!(pose, before);
    lean.apply(&mut pose, 1, 2.);
    let up = pose.nodes[1].rotation * Vec3::Y;
    assert!(up.x > 0. && up.z.abs() < 1e-6);
    assert!((up.x - (tilt * Vec3::Y).z).abs() < 1e-6);
    lean.apply(&mut pose, 2, 0.5);
    let half = pose.nodes[2].rotation;
    assert!((half * half).abs_diff_eq(tilt, 1e-6));
}

// The incoming thigh points through the standing leg. Independent foot
// locks or a post-IK ankle clamp can leave the shin inside the other knee.
#[wasm_bindgen_test(unsupported = test)]
fn a_crossing_swing_clears_the_loaded_leg() {
    struct Edge(usize);
    impl CharacterHooks for Edge {
        fn floor_height(&mut self, foot: usize, _: Vec3) -> Option<f32> {
            (foot == self.0).then_some(0.)
        }
    }
    let rig = rig();
    for (loaded, stance, swing, sign) in [(0, 1, 4, 1.), (1, 4, 1, -1.)] {
        let db = database(1, 0, |_, _, r| {
            r.contacts.fill(1.);
            r.rotations[swing] = Quat::from_rotation_z(-sign * 0.45);
            r.rotations[swing + 2] = r.rotations[swing].inverse();
        });
        let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
        actor.set_adaptation(ADAPT);
        actor
            .tick(&rig, MotionRoot::default(), stationary(), &mut Edge(loaded))
            .unwrap();
        let planted = joint(&actor, &rig, stance + 2);
        assert!(
            (planted.w_axis.x + sign * 0.1).abs() < 0.001,
            "stance displaced"
        );
        for part in [1, 2] {
            let gap = joint(&actor, &rig, swing + part).w_axis.x
                - joint(&actor, &rig, stance + part).w_axis.x;
            assert!(sign * gap > 0.08, "part {part} overlaps at {gap}");
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn airborne_knees_can_cross_even_with_the_ankles_apart() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut pose = [Quat::IDENTITY; 7];
    // The ankle lies directly under the hip, so thigh yaw only moves
    // the knee. The counter-rotated soles remain parallel.
    for (i, sign) in [(1, 1.), (4, -1.)] {
        pose[i] = Quat::from_rotation_y(sign * std::f32::consts::FRAC_PI_3);
        pose[i + 2] = pose[i].inverse();
    }
    let take = MotionTake::new(&[airborne(Vec3::Y * 1.5); 2], &[pose, pose].concat()).unwrap();
    actor.play(&take).unwrap();
    actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut ())
        .unwrap();
    let x = |id| joint(&actor, &rig, id).w_axis.x;
    assert!(x(5) - x(2) > 0.08, "knees overlap");
    assert!((x(6) - x(3) - 0.2).abs() < 0.001, "feet drifted apart");
}

// During a roll a small inward turn can activate knee guidance for one
// tick. Shortening a nearly straight leg then throws the knee far forward.
#[wasm_bindgen_test(unsupported = test)]
fn airborne_knee_guidance_preserves_an_extended_leg() {
    let mut rig = rig();
    rig.nodes[2].rest.translation.z = 0.02;
    rig.nodes[3].rest.translation.z = -0.02;
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut pose = [Quat::IDENTITY; 7];
    pose[1] = Quat::from_rotation_y(std::f32::consts::FRAC_PI_3);
    pose[3] = pose[1].inverse();
    let take = MotionTake::new(&[airborne(Vec3::Y * 1.5); 2], &[pose, pose].concat()).unwrap();
    actor.play(&take).unwrap();
    actor
        .tick(&rig, MotionRoot::default(), stationary(), &mut ())
        .unwrap();
    let hip = joint(&actor, &rig, 1).w_axis.truncate();
    let knee = joint(&actor, &rig, 2).w_axis.truncate() - hip;
    let ankle = joint(&actor, &rig, 3).w_axis.truncate() - hip;
    assert!(knee.x < 0.015, "knee still turned inward: {knee:?}");
    assert!(
        ankle.abs_diff_eq(-0.8 * Vec3::Y, 0.001),
        "ankle moved: {ankle:?}"
    );
}

// An in-place pivot can carry the root beyond both anchors. After
// braking, recover balance without sliding either boot to fake a step.
#[wasm_bindgen_test(unsupported = test)]
fn settling_after_lateral_motion_keeps_weight_over_the_planted_feet() {
    let rig = rig();
    let db = database(1, 0, |_, _, row| row.contacts.fill(1.));
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    actor.set_adaptation(ADAPT);
    let mut root = MotionRoot::default();
    for tick in 0..72 {
        let mut floor = Floor {
            root: MotionRoot {
                pos: Vec3::X * (0.0075 * tick.min(24) as f32),
                yaw: 0.,
            },
            height: Some(0.),
        };
        root = actor
            .tick(&rig, root, stationary(), &mut floor)
            .unwrap()
            .root;
        for (ankle, x) in [(3, -0.1), (6, 0.1)] {
            let foot = root.pos + joint(&actor, &rig, ankle).transform_point3(feet()[0].sole[0]);
            assert!((foot.x - x).abs() < 0.001, "boot slid at {tick}: {foot:?}");
        }
    }
    let x = root.pos.x + joint(&actor, &rig, 0).w_axis.x;
    assert!((-0.1..0.1).contains(&x), "hips outside the stance at {x}");
}

#[wasm_bindgen_test(unsupported = test)]
fn mid_take_start_skips_past_travel_and_keeps_the_warp_clock() {
    let rig = rig();
    let db = database(1, 0, |_, _, _| {});
    let mut actor = CharacterAnimator::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut frames = [airborne(Vec3::Y); 5];
    for (i, f) in frames.iter_mut().enumerate() {
        f.root.pos = Vec3::Z * (i * i) as f32;
    }
    let take = action(&frames)
        .with_warp_window(MotionWarpWindow { start: 0, end: 3 })
        .unwrap();
    let root = MotionRoot {
        pos: Vec3::X,
        yaw: 0.,
    };
    let target = MotionRoot {
        pos: Vec3::Z * 4.,
        yaw: 0.,
    };
    let mut hooks = Warp {
        target: Some(target),
        ..Default::default()
    };
    actor.play_from(&take, 2).unwrap();
    let start = actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
    assert_eq!(start.root, root);
    assert!(hooks.calls.is_empty());
    assert_eq!(actor.play_from(&take, 4), Err(MotionError::InvalidTake));
    let aligned = actor.tick(&rig, root, stationary(), &mut hooks).unwrap();
    assert_eq!(hooks.calls, [3]);
    assert_eq!(aligned.root, target);
    actor.play_from(&take, 3).unwrap();
    let end = actor.tick(&rig, target, stationary(), &mut hooks).unwrap();
    assert_eq!(end.root.pos, Vec3::Z * 11.);
    assert_eq!(
        end.source,
        MotionSource::Action {
            frame: 4,
            last: true
        }
    );
    assert!(
        actor
            .tick(&rig, end.root, stationary(), &mut ())
            .unwrap()
            .changed
    );
}
