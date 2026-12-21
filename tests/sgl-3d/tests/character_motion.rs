//! Only root targets enter the actor. Compare against the original held-out
//! motion_compare capture, including the cumulative cut count at every tick.
#[path = "../fixtures/character/kaze.rs"]
mod kaze;

use kaze::{JOINTS, Kaze, Result, recording, trajectory};
use sgl_3d::{
    animation::*,
    asset::load_slice,
    glam::{Quat, Vec3},
};

const DATABASE: &[u8] = include_bytes!("../fixtures/character/mm_db.bin");

#[wasm_bindgen_test::wasm_bindgen_test(unsupported = test)]
fn option_e_held_out_routine() {
    compare_recording().unwrap();
}

fn angle(actual: Quat, expected: Quat) -> f64 {
    assert!(actual.is_finite() && actual.is_normalized());
    let a = actual.as_dquat().normalize();
    let b = expected.as_dquat().normalize();
    let chord = (a - b).length().min((a + b).length());
    4. * (0.5 * chord).asin().to_degrees()
}

fn compare_recording() -> Result<()> {
    let path = recording();
    let mut rig = load_slice(include_bytes!("../fixtures/character/kaze.glb"))?.rig;
    let mut kaze = Kaze::new(&mut rig)?;
    let db = MotionDatabase::from_bytes(DATABASE, JOINTS.len())?;
    let mut animator = CharacterAnimator::new(&db, &rig, &kaze.bones, kaze.feet())?;
    let mut root = path[0];
    let mut work = IkWorkspace::default();
    let mut transitions = 0;
    let mut hair = vec![false; rig.nodes.len()];
    let mut lantern = vec![None; rig.nodes.len()];
    for spring in &rig.springs.springs {
        for pair in spring.joints.windows(2) {
            let node = pair[0].node;
            match spring.name.as_deref() {
                Some("Hair") => hair[node] = true,
                Some("lantern") => lantern[node] = Some(pair[1].node),
                _ => {}
            }
        }
    }
    let expected = include_bytes!("../fixtures/character/option_e.bin");
    let mut words = expected
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    for i in 0..path.len() {
        let step = animator.tick(&rig, root, trajectory(&path, i), &mut kaze)?;
        root = step.root;
        let pose = animator.pose();
        let MotionSource::Locomotion(frame) = step.source else {
            panic!("action during recorded locomotion")
        };
        transitions += u32::from(step.changed);
        assert_eq!(Some(frame as u32), words.next(), "selection at tick {i}");
        assert_eq!(Some(transitions), words.next(), "transition at tick {i}");
        let mut next = || f32::from_bits(words.next().unwrap());
        let compare = |name: &str, values: &[f32], next: &mut dyn FnMut() -> f32| {
            for &value in values {
                let reference = next();
                assert!(
                    (value - reference).abs() < 0.0001,
                    "{name} at tick {i}: expected {reference}, got {value}"
                );
            }
        };
        compare("world position", &root.pos.to_array(), &mut next);
        compare("heading", &[root.yaw], &mut next);
        for c in step.contacts.unwrap().into_iter().chain(step.anticipated) {
            assert!((c - next()).abs() <= 1. / 65535., "contact at tick {i}");
        }
        compare(
            "world hips",
            &(root.pos + root.rotation() * step.hip).to_array(),
            &mut next,
        );
        for leg in kaze.limbs {
            let (_, q, p) = pose
                .node_global(&rig, leg.tip, &mut work)
                .unwrap()
                .to_scale_rotation_translation();
            compare(
                "world ankle",
                &(root.pos + root.rotation() * p).to_array(),
                &mut next,
            );
            let reference = Quat::from_array(std::array::from_fn(|_| next()));
            let error = angle(root.rotation() * q, reference);
            assert!(error < 0.01, "foot at tick {i}: {error}°");
        }
        for (id, node) in pose.nodes.iter().enumerate() {
            compare("translation", &node.translation.to_array(), &mut next);
            let reference = Quat::from_array(std::array::from_fn(|_| next()));
            let error = angle(node.rotation, reference);
            let name = rig.nodes[id].name.as_deref().unwrap_or("rotation");
            if let Some(child) = lantern[id] {
                // Measure this link from a common pivot. The hidden staff
                // scales it down to micrometres, so angle alone misleads.
                let (scale, _, _) = pose
                    .node_global(&rig, id, &mut work)
                    .unwrap()
                    .to_scale_rotation_translation();
                let link = (scale * pose.nodes[child].translation).as_dvec3();
                let displacement =
                    (node.rotation.as_dquat() * link - reference.as_dquat() * link).length();
                assert!(displacement < 1e-6, "{name} at tick {i}: {displacement} m");
            } else {
                let limit = if hair[id] { 0.05 } else { 0.01 };
                assert!(error < limit, "{name} at tick {i}: {error}°");
            }
            compare("scale", &node.scale.to_array(), &mut next);
        }
        compare("morph", &pose.morph_weights, &mut next);
    }
    assert_eq!(words.next(), None, "replay stopped early");
    assert_eq!((path.len(), transitions), (600, 22));
    Ok(())
}

// The first 256 frames of the original forward walk, before compression.
// Its last 36 rows have different future targets when cut to this length.
#[wasm_bindgen_test::wasm_bindgen_test(unsupported = test)]
fn bake_matches_original_search_features() {
    bake_comparison().unwrap();
}

fn bake_comparison() -> Result<()> {
    let mut rig = load_slice(include_bytes!("../fixtures/character/kaze.glb"))?.rig;
    let mut kaze = Kaze::new(&mut rig)?;
    let mut frames = Vec::new();
    let mut rotations = Vec::new();
    for sample in include_bytes!("../fixtures/character/bake_samples.bin").chunks_exact(96 * 4) {
        let mut source = sample
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let [x, z, yaw, hx, hy, hz, l, r] = std::array::from_fn(|_| source.next().unwrap());
        frames.push(MotionFrame {
            root: MotionRoot {
                pos: Vec3::new(x, 0., z),
                yaw,
            },
            hip: Vec3::new(hx, hy, hz),
            contacts: Some([l, r]),
        });
        for _ in JOINTS {
            rotations.push(Quat::from_array(std::array::from_fn(|_| {
                source.next().unwrap()
            })));
        }
    }
    let take = MotionTake::new(&frames, &rotations)?;
    let baked = MotionDatabase::bake(&rig, &kaze.bones, kaze.feet(), &[take])?;
    let read = |b: &[u8]| f32::from_le_bytes(b[..4].try_into().unwrap());
    // Independent population deviations from the Python compiler's 220
    // complete rows, grouped in trajectory, ankle, hip and rate order.
    for (column, weight) in [
        (0, 15.618969),
        (2, 12.495175),
        (12, 14.542425),
        (15, 1.9998793),
        (18, 13.791258),
        (21, 1.614024),
        (24, 4.9088883),
        (27, 0.29061294),
    ] {
        let got = read(&baked[20 + column * 4..]);
        assert!(
            (got - weight).abs() < 0.0001,
            "weight {column}: {got} vs {weight}"
        );
    }
    let takes = u32::from_le_bytes(DATABASE[12..16].try_into().unwrap()) as usize;
    for i in 0..220 {
        for j in 0..30 {
            let got = read(&baked[144 + i * 120 + j * 4..]);
            let expected = read(&DATABASE[140 + 4 * takes + (1800 + i) * 120 + j * 4..]);
            assert!(
                (got - expected).abs() < 0.0001,
                "row {i} feature {j}: {got} vs {expected}"
            );
        }
    }
    if !cfg!(debug_assertions) {
        let db = MotionDatabase::from_bytes(&baked, JOINTS.len())?;
        let mut actor = CharacterAnimator::new(&db, &rig, &kaze.bones, kaze.feet())?;
        let path: Vec<_> = frames.iter().map(|f| f.root).collect();
        let mut root = path[0];
        for i in 0..path.len() {
            let step = actor.tick(&rig, root, trajectory(&path, i), &mut kaze)?;
            let MotionSource::Locomotion(j) = step.source else {
                unreachable!()
            };
            let frame = frames[j];
            if i < 8 {
                assert!(step.hip.abs_diff_eq(frame.hip, 0.0001));
            }
            for (a, b) in step
                .contacts
                .unwrap()
                .into_iter()
                .zip(frame.contacts.unwrap())
            {
                assert!((a - b).abs() <= 1. / 65535.);
            }
            root = step.root;
        }
    }
    Ok(())
}

// An uninterrupted positive wrist spin should carry on past a half-turn,
// even when the endpoint alone suggests a shorter negative rotation.
#[wasm_bindgen_test::wasm_bindgen_test(unsupported = test)]
fn wrist_keeps_turning_through_a_half_turn() {
    let mut rig = load_slice(include_bytes!("../fixtures/character/kaze.glb"))
        .unwrap()
        .rig;
    let kaze = Kaze::new(&mut rig).unwrap();
    let db = MotionDatabase::from_bytes(DATABASE, JOINTS.len()).unwrap();
    let model =
        MotionTransitionModel::from_bytes(include_bytes!("../fixtures/character/transition.sgtn"))
            .unwrap();
    let mut actor = CharacterAnimator::new(&db, &rig, &kaze.bones, kaze.feet())
        .unwrap()
        .with_transition_model(&model)
        .unwrap();
    let root = MotionRoot::default();
    let target = MotionTrajectory::from_velocity(root, Vec3::ZERO, 0.);
    let spin = |start: f32, speed: f32, count| {
        let mut rotations = vec![Quat::IDENTITY; count * JOINTS.len()];
        for (i, pose) in rotations.chunks_exact_mut(JOINTS.len()).enumerate() {
            pose[9] = Quat::from_rotation_x((start + speed * i as f32).to_radians());
        }
        MotionTake::new(
            &vec![
                MotionFrame {
                    root,
                    hip: Vec3::Y,
                    contacts: None
                };
                count
            ],
            &rotations,
        )
        .unwrap()
    };
    let tick = |actor: &mut CharacterAnimator| {
        actor.tick(&rig, root, target, &mut ()).unwrap();
        actor.pose().nodes[kaze.bones[9]].rotation
    };
    actor.play(&spin(-12.5, 12.5, 2)).unwrap();
    tick(&mut actor);
    let mut last = tick(&mut actor);
    actor.play(&spin(31.5, 12.5, 13)).unwrap();
    for _ in 0..12 {
        let now = tick(&mut actor);
        let delta = (now * last.inverse()) * Vec3::Y;
        assert!(
            delta.z > 0. && angle(last, now) < 25.,
            "wrist step {:?}°",
            angle(last, now)
        );
        last = now;
    }
    // With only two ticks left, the ordinary blend must unwrap the
    // two incoming offsets across the same boundary.
    actor.reset();
    actor.play(&spin(0., 0., 2)).unwrap();
    tick(&mut actor);
    tick(&mut actor);
    actor.play(&spin(179., 2., 3)).unwrap();
    let a = tick(&mut actor);
    let b = tick(&mut actor);
    assert!(angle(a, b) < 25., "short tail step {:?}°", angle(a, b));
}
