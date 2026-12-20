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
        sole: [
            Vec3::new(0., -0.1, -0.05),
            Vec3::new(0., -0.1, 0.1),
            Vec3::new(0., -0.08, 0.14),
        ],
        half_width: 0.04,
        margin: 0.,
    })
}

fn database(
    takes: usize,
    feature: usize,
    mut edit: impl FnMut(usize, usize, &mut [f32]),
) -> MotionDatabase {
    let mut data = vec![0.; 30];
    data[feature] = 10.;
    for take in 0..takes {
        for i in 0..48 {
            let mut row = [0.; 67];
            row[0] = (47 - i) as f32;
            row[35] = 0.9;
            for q in row[39..].chunks_exact_mut(4) {
                q[3] = 1.;
            }
            edit(take, i, &mut row);
            data.extend(row);
        }
    }
    MotionDatabase::from_bytes(bytemuck::cast_slice(&data), 7).unwrap()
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
            r[34] = 0.01 * t;
            Quat::from_rotation_z(t * 0.04)
        } else {
            r[1] = 1.;
            r[34] = 0.3 - t * 0.03;
            Quat::from_rotation_x(0.5 + t * 0.06)
        };
        r[39..43].copy_from_slice(&q.to_array());
    });
    let rig = rig();
    let mut m = MotionMatcher::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut pose = Pose::rest(&rig);
    for i in 0..=8 {
        let mut target = stationary();
        if i == 8 {
            target.future[0].pos.x = 1.;
        }
        let step = m.step(MotionRoot::default(), target, &mut pose).unwrap();
        m.observe(&rig, &pose, step.root).unwrap();
        if i == 8 {
            assert!(step.changed);
            assert_eq!(step.frame, 49);
            assert!((step.hip.x - 0.08).abs() < 1e-6);
            assert!(
                pose.nodes[0]
                    .rotation
                    .abs_diff_eq(Quat::from_rotation_z(0.32), 1e-5)
            );
        }
    }
    m.reset();
    let step = m
        .step(MotionRoot::default(), stationary(), &mut pose)
        .unwrap();
    assert!(!step.changed && step.hip.x.abs() < 1e-6);
    assert!(pose.nodes[0].rotation.abs_diff_eq(Quat::IDENTITY, 1e-6));
}

// The actor's actual ankle is moved by a post-process. A matcher sampling
// its own uncorrected body instead will continue the first take.
#[wasm_bindgen_test(unsupported = test)]
fn next_search_uses_the_solved_ankle_in_heading_space() {
    let db = database(2, 12, |t, _, r| r[13] = if t == 0 { -0.1 } else { 0.25 });
    let rig = rig();
    let mut m = MotionMatcher::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut pose = Pose::rest(&rig);
    let root = MotionRoot {
        pos: Vec3::new(8., 0., 2.),
        yaw: PI / 2.,
    };
    let trajectory = MotionTrajectory {
        next: root,
        future: [root; 3],
    };
    for _ in 0..8 {
        m.step(root, trajectory, &mut pose).unwrap();
        pose.nodes[1].translation.x = 0.25;
        m.observe(&rig, &pose, root).unwrap();
    }
    let step = m.step(root, trajectory, &mut pose).unwrap();
    assert!(step.changed && step.frame >= 48);
}

// The world moves beneath a stationary two-foot stance. Reading the raw
// ankle or locking in asset space would drift by 5 cm at the end.
#[wasm_bindgen_test(unsupported = test)]
fn a_planted_sole_stays_in_world_space_across_root_corrections() {
    let db = database(1, 0, |_, _, r| r[37..39].fill(1.));
    let rig = rig();
    let mut m = MotionMatcher::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut pose = Pose::rest(&rig);
    let mut ik = IkWorkspace::default();
    for i in 0..11 {
        let root = MotionRoot {
            pos: Vec3::Z * (0.005 * i as f32),
            yaw: 0.,
        };
        m.step(root, stationary(), &mut pose).unwrap();
        m.ground(&rig, &mut pose, root, 0.).unwrap();
        m.observe(&rig, &pose, root).unwrap();
        for (j, x) in [(3, -0.1), (6, 0.1)] {
            let ankle = pose.node_global(&rig, j, &mut ik).unwrap();
            let point = root.pos + ankle.transform_point3(Vec3::new(0., -0.1, 0.1));
            assert!(point.distance(Vec3::new(x, 0., 0.1)) < 0.001, "{point:?}");
        }
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn broken_take_boundaries_and_misbound_legs_are_rejected() {
    // Without a complete lookahead, an exhausted cursor could step off the end.
    let mut rows = vec![0f32; 30 + 37 * 67];
    for (i, r) in rows[30..].chunks_exact_mut(67).enumerate() {
        r[0] = (36 - i) as f32;
        for q in r[39..].chunks_exact_mut(4) {
            q[3] = 1.;
        }
    }
    // Truncate the first sample, leaving an otherwise valid short take.
    let mut short = rows.clone();
    short.drain(30..30 + 67);
    assert!(MotionDatabase::from_bytes(bytemuck::cast_slice(&short), 7).is_err());
    let db = MotionDatabase::from_bytes(bytemuck::cast_slice(&rows), 7).unwrap();
    rows[30 + 67] = 0.;
    assert!(MotionDatabase::from_bytes(bytemuck::cast_slice(&rows), 7).is_err());
    let mut legs = feet();
    legs[0].leg.tip = 6;
    assert!(MotionMatcher::new(&db, &rig(), &JOINTS, legs).is_err());
}

// A quarter-turn about X in the imported rig puts the pelvis's heading
// axis on local Z. Reading its parent-local Y would select the still take.
#[wasm_bindgen_test(unsupported = test)]
fn pelvis_yaw_is_measured_in_the_same_frame_as_the_database() {
    let db = database(2, 27, |t, i, r| {
        if t == 0 {
            r[39..43].copy_from_slice(&Quat::from_rotation_y(i as f32 / 60.).to_array());
        } else {
            r[28] = 1.;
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
    let mut pose = Pose::rest(&rig);
    let mut m = MotionMatcher::new(&db, &rig, &JOINTS, feet()).unwrap();
    for _ in 0..8 {
        let step = m
            .step(MotionRoot::default(), stationary(), &mut pose)
            .unwrap();
        m.observe(&rig, &pose, step.root).unwrap();
    }
    let step = m
        .step(MotionRoot::default(), stationary(), &mut pose)
        .unwrap();
    assert!(step.changed && step.frame >= 48);
}

// The last scheduled search can play exactly to the endpoint. Prediction
// must stop there even though another take immediately follows it.
#[wasm_bindgen_test(unsupported = test)]
fn support_lookahead_stops_at_the_take_boundary() {
    let db = database(2, 0, |take, i, r| {
        if take == 0 && i == 47 {
            r[37] = 1.;
        }
        if take == 1 {
            r[38] = 1.;
        }
    });
    let rig = rig();
    let mut pose = Pose::rest(&rig);
    let mut m = MotionMatcher::new(&db, &rig, &JOINTS, feet()).unwrap();
    for i in 0..=48 {
        let s = m
            .step(MotionRoot::default(), stationary(), &mut pose)
            .unwrap();
        m.observe(&rig, &pose, s.root).unwrap();
        match i {
            40 => assert!(!s.changed),
            45..=47 => assert_eq!(s.anticipated, [1., 0.]),
            48 => assert!(s.changed && s.frame == 1),
            _ => (),
        }
    }
}

// A fresh landing after a gap must not pull the feet back to the old floor anchors.
#[wasm_bindgen_test(unsupported = test)]
fn skipping_grounding_releases_the_old_plants() {
    let db = database(1, 0, |_, _, r| r[37..39].fill(1.));
    let rig = rig();
    let mut m = MotionMatcher::new(&db, &rig, &JOINTS, feet()).unwrap();
    let mut pose = Pose::rest(&rig);
    for i in 0..3 {
        let root = MotionRoot {
            pos: Vec3::Z * (i as f32 * 0.05),
            yaw: 0.,
        };
        m.step(root, stationary(), &mut pose).unwrap();
        if i != 1 {
            m.ground(&rig, &mut pose, root, 0.).unwrap();
        }
        m.observe(&rig, &pose, root).unwrap();
    }
    let ankle = pose
        .node_global(&rig, 3, &mut IkWorkspace::default())
        .unwrap()
        .w_axis;
    assert!(ankle.z.abs() < 0.001);
}
