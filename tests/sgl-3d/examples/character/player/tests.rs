use super::*;
use crate::{asset, controls::Controls};
use sgl_3d::{asset::load, glam::Mat4};
use winit::keyboard::KeyCode;

fn player() -> Result<Player> {
    Player::new(load(&asset("kaze.glb"))?.rig, false)
}

fn joint(p: &mut Player, id: usize) -> Mat4 {
    let model = p
        .animator
        .pose()
        .node_global(&p.rig, id, &mut p.world.kaze.ik)
        .unwrap();
    Mat4::from_rotation_translation(p.root.rotation(), p.root.pos) * model
}

#[test]
fn running_jump_loads_either_boot_and_returns_to_a_run() -> Result<()> {
    let mut p = player()?;
    let mut keys = Controls::default();
    keys.key(KeyCode::KeyW, true);
    keys.key(KeyCode::ShiftLeft, true);
    let boots = p.world.kaze.feet();
    // Opposite mid-stance phases on the same approach.
    for (approach, loaded) in [(91, boots[1]), (116, boots[0])] {
        p.restart();
        for _ in 0..approach {
            p.step(keys.sample(0.))?;
        }
        let sole = joint(&mut p, loaded.leg.tip);
        let point = loaded
            .sole
            .into_iter()
            .min_by(|a, b| {
                sole.transform_point3(loaded.ankle_from_shoe * *a)
                    .y
                    .total_cmp(&sole.transform_point3(loaded.ankle_from_shoe * *b).y)
            })
            .unwrap();
        let point = loaded.ankle_from_shoe * point;
        let anchor = sole.transform_point3(point);
        let mut clearance = 0f32;
        let mut apex = Vec::new();
        let mut recovery = Vec::new();
        // A quick tap between two frames must register exactly once.
        keys.key(KeyCode::Space, true);
        keys.key(KeyCode::Space, false);
        for tick in 0..86 {
            let step = p.step(keys.sample(0.))?;
            if matches!(step.source, MotionSource::Locomotion(_)) {
                recovery.push(boots.map(|boot| joint(&mut p, boot.leg.tip).w_axis.z));
            }
            if tick < 12 {
                // The same point of the planted boot must stay down as the
                // knees bend. Swapping the leading leg drags it forwards.
                let now = joint(&mut p, loaded.leg.tip).transform_point3(point);
                assert!(
                    now.y.abs() < 0.025 && (now - anchor).with_y(0.).length() < 0.02,
                    "slipping at {approach}+{tick}: {anchor:?} -> {now:?}"
                );
            }
            let low = boots
                .into_iter()
                .map(|boot| {
                    let ankle = joint(&mut p, boot.leg.tip);
                    boot.sole
                        .map(|v| ankle.transform_point3(boot.ankle_from_shoe * v).y)
                        .into_iter()
                        .fold(f32::INFINITY, f32::min)
                })
                .fold(f32::INFINITY, f32::min);
            assert!(low >= -0.001, "foot through floor at {approach}+{tick}");
            clearance = clearance.max(low);
            if p.root.pos.y > 0.5 {
                apex.push(boots.map(|boot| joint(&mut p, boot.leg.mid).w_axis.truncate()));
            }
        }
        assert!(clearance > 0.5, "feet never cleared the floor");
        // A one-frame change of bend plane at the apex used to pull
        // the knees several centimetres sideways and immediately back.
        for trio in apex.windows(3) {
            for (side, knee) in trio[1].iter().enumerate() {
                let midpoint = trio[0][side].lerp(trio[2][side], 0.5);
                let error = knee.distance(midpoint);
                assert!(error < 0.01, "knee {side} popped {error} m near the apex");
            }
        }
        // Once the boot rolls forward, releasing the plant should not
        // kick it several centimetres backward for a single frame.
        for frame in recovery.windows(3) {
            for (side, boot) in frame[1].iter().enumerate() {
                let back = frame[0][side].min(frame[2][side]) - boot;
                assert!(
                    back < 0.01,
                    "boot {side} bounced back {back} m after landing"
                );
            }
        }
        let start = p.root.pos;
        for _ in 0..18 {
            assert!(matches!(
                p.step(keys.sample(0.))?.source,
                MotionSource::Locomotion(_)
            ));
        }
        assert!(
            p.root.pos.y.abs() < 0.001 && p.root.pos.z - start.z > 0.30,
            "did not recover running speed on the ground"
        );
    }
    Ok(())
}

#[test]
fn wave_lifts_the_wrist_without_changing_footwork() -> Result<()> {
    let mut p = player()?;
    let smile = face_morph(&p.rig, "Fcl_MTH_Fun")?;
    let mut baseline = Vec::new();
    let mut keys = Controls::default();
    keys.key(KeyCode::AltLeft, true);
    keys.key(KeyCode::KeyA, true);
    let b = p.world.kaze.bones;
    let mut high = f32::NEG_INFINITY;
    let mut smiled = false;
    for gesture in [false, true] {
        p.restart();
        for tick in 0..120 {
            if gesture && tick == 8 {
                keys.key(KeyCode::KeyV, true);
                keys.key(KeyCode::KeyV, false);
            }
            let step = p.step(keys.sample(0.))?;
            let feet = [b[16], b[20]].map(|i| joint(&mut p, i));
            let mouth = p.animator.pose().morph_weights[smile];
            if gesture {
                assert_eq!(
                    (step.source, step.root, feet),
                    baseline[tick],
                    "changed gait at {tick}"
                );
                let wrist = joint(&mut p, b[13]).w_axis.y - joint(&mut p, b[5]).w_axis.y;
                high = high.max(wrist);
                smiled |= wrist > 0. && mouth > 0.;
            } else {
                assert_eq!(mouth, 0., "smiled without waving at {tick}");
                baseline.push((step.source, step.root, feet));
            }
        }
    }
    assert!(
        high > 0. && p.root.pos.x > 0.5,
        "highest wrist relative to base of head {high}, root {:?}",
        p.root
    );
    assert!(smiled, "the raised wave never drove the smile");
    assert_eq!(
        p.animator.pose().morph_weights[smile],
        0.,
        "smile held after the wave"
    );
    Ok(())
}

// New movement during a standing landing should interrupt recovery even
// when it arrives several frames after the earliest possible resumption.
#[test]
fn move_after_footfall_interrupts_standing_recovery() -> Result<()> {
    let mut p = player()?;
    let mut airborne = false;
    p.step(Input {
        action: Some(Action::Jump),
        ..Default::default()
    })?;
    for _ in 0..100 {
        let step = p.step(Input::default())?;
        if step.root.pos.y > 0.3 {
            airborne = true;
        }
        if airborne && step.root.pos.y.abs() < 0.001 && step.contacts.is_some() {
            break;
        }
    }
    for _ in 0..12 {
        assert!(matches!(
            p.step(Input::default())?.source,
            MotionSource::Action { .. }
        ));
    }
    let walk = Input {
        direction: Vec3::Z,
        ..Default::default()
    };
    p.step(walk)?;
    assert!(matches!(p.step(walk)?.source, MotionSource::Locomotion(_)));
    Ok(())
}

#[test]
fn angled_climb_lines_up_at_hand_contact_and_finishes_on_terrace() -> Result<()> {
    let mut p = player()?;
    p.root = MotionRoot {
        pos: Vec3::new(1., 0., LIP - 0.73),
        yaw: 0.24,
    };
    let mut step = p.step(Input {
        action: Some(Action::Climb),
        ..Input::default()
    })?;
    for _ in 0..18 {
        step = p.step(Input::default())?;
    }
    assert!(matches!(
        step.source,
        MotionSource::Action { frame: 18, .. }
    ));
    assert!(p.root.yaw.abs() < 1e-5 && (p.root.pos.x - 1.).abs() < 1e-5);
    assert!((LIP - p.root.pos.z - 0.357).abs() < 0.001);
    for _ in 18..64 {
        p.step(Input::default())?;
    }
    assert!(p.world.above && p.root.pos.z > LIP + 0.45 && (p.root.pos.y - HEIGHT).abs() < 1e-5);
    Ok(())
}

// Exercise both planted feet with different input-to-search offsets. A
// plausible landing must be near the floor when it starts carrying weight.
#[test]
fn running_reversal_keeps_weight_on_the_ground() -> Result<()> {
    let mut p = player()?;
    let boots = p.world.kaze.feet();
    for (approach, side) in [(93, 0.01), (116, -0.01)] {
        p.restart();
        let mut input = Input {
            direction: Vec3::Z,
            run: true,
            ..Input::default()
        };
        for _ in 0..approach {
            p.step(input)?;
        }
        input.direction = Vec3::new(side, 0., -1.);
        let mut loaded = [false; 2];
        for _ in 0..60 {
            let contacts = p.step(input)?.contacts.unwrap();
            for (k, boot) in boots.iter().enumerate() {
                if contacts[k] > 0.85 {
                    let ankle = joint(&mut p, boot.leg.tip);
                    let low = boot
                        .sole
                        .map(|v| ankle.transform_point3(boot.ankle_from_shoe * v).y)
                        .into_iter()
                        .fold(f32::INFINITY, f32::min);
                    assert!(low.abs() < 0.03, "boot {k} took weight at {low} m");
                    loaded[k] = true;
                }
            }
        }
        assert!(loaded[0] && loaded[1], "never transferred weight");
        assert!((p.root.rotation() * Vec3::Z).z < -0.95);
        let start = p.root.pos;
        for _ in 0..20 {
            p.step(input)?;
        }
        assert!(
            p.root.pos.z < start.z - 0.3,
            "did not push off into the run"
        );
    }
    Ok(())
}

#[test]
fn interrupt_a_punch_and_rejoin_the_middle_of_a_dance() -> Result<()> {
    use sgl_3d::glam::Quat;
    // Observe the actual blend before any game layers or foot corrections.
    struct Capture([usize; 22], [Quat; 22]);
    impl CharacterHooks for Capture {
        fn layers(&mut self, _: &Rig, pose: &mut Pose, _: &MotionStep) {
            self.1 = self.0.map(|j| pose.nodes[j].rotation);
        }
    }
    let mut p = player()?;
    let mut take = |action| {
        p.library
            .get(action, p.animator.pose(), &p.rig, &mut p.world.kaze)
            .clone()
    };
    let punch = take(Action::Attack);
    let dance = take(Action::Dance);
    let mut capture = Capture(p.world.kaze.bones, [Quat::IDENTITY; 22]);
    let mut tick = |actor: &mut CharacterAnimator| -> Result<_> {
        let targets = MotionTrajectory::from_velocity(p.root, Vec3::ZERO, 0.);
        let step = actor.tick(&p.rig, p.root, targets, &mut capture)?;
        p.root = step.root;
        Ok((capture.1, step.hip, step.source))
    };
    let actor = &mut p.animator;
    // Reference the same take uninterrupted. Include a five-tick tail.
    for (alignment, length) in [(67, 12), (175, 5)] {
        actor.reset();
        actor.play_from(&dance, alignment + length - 2)?;
        tick(actor)?;
        let reference = [tick(actor)?, tick(actor)?];
        actor.reset();
        actor.play_from(&dance, 35)?;
        tick(actor)?;
        tick(actor)?;
        actor.play_from(&punch, 4)?;
        for _ in 0..4 {
            tick(actor)?;
        }
        let (a, x, _) = tick(actor)?;
        let (b, y, _) = tick(actor)?;
        actor.play_from(&dance, alignment)?;
        let (c, z, _) = tick(actor)?;
        assert!((z - y).abs_diff_eq(y - x, 1e-5));
        for i in 0..22 {
            let expected = b[i] * a[i].inverse() * b[i];
            assert!(
                c[i].abs_diff_eq(expected, 1e-5) || c[i].abs_diff_eq(-expected, 1e-5),
                "velocity at {}",
                JOINTS[i]
            );
        }
        for _ in 2..length - 1 {
            tick(actor)?;
        }
        for (expected, hip, source) in reference {
            let (actual, now, frame) = tick(actor)?;
            assert_eq!(frame, source);
            assert!(hip.abs_diff_eq(now, 1e-5));
            for i in 0..22 {
                assert!(
                    actual[i].abs_diff_eq(expected[i], 1e-5),
                    "rejoin at {}",
                    JOINTS[i]
                );
            }
        }
    }
    Ok(())
}
