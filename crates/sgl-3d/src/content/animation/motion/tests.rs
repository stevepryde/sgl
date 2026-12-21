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
                features: [0.; 30],
                hip: Vec3::Y * 0.9,
                contacts: [0.; 2],
                rotations: [Quat::IDENTITY; 7],
            };
            edit(take, i, &mut row);
            features.push(row.features);
            frames.push(MotionFrame {
                root: MotionRoot::default(),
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
