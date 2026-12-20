//! Replay the untouched, held-out motion_compare route against the old binary's
//! full output. Only root targets go in. Expected poses never enter the actor.
#[path = "../fixtures/character/kaze.rs"]
mod kaze;

use kaze::{JOINTS, Kaze, Result, recording, trajectory};
use sgl_3d::{
    animation::*,
    asset::load_slice,
    glam::{Quat, Vec3},
};

const ORIGINAL: &[u8] = include_bytes!("../fixtures/character/mm_db.bin");

#[wasm_bindgen_test::wasm_bindgen_test(unsupported = test)]
fn option_e_held_out_routine() {
    compare_recording(ORIGINAL).unwrap();
}

fn compare_recording(data: &[u8]) -> Result<()> {
    let path = recording();
    let mut rig = load_slice(include_bytes!("../fixtures/character/kaze.glb"))?.rig;
    let mut kaze = Kaze::new(&mut rig)?;
    let db = MotionDatabase::from_bytes(data, JOINTS.len())?;
    let mut animator = CharacterAnimator::new(&db, &rig, &kaze.bones, kaze.feet())?;
    let mut root = path[0];
    let mut work = IkWorkspace::default();
    let mut transitions = 0;
    // On Linux x86_64 the simulated hair turns differ by up to 0.021°.
    // At 0.05° even a 10 cm link moves less than 0.1 mm. Kaze hides the
    // staff at 1/10,000 scale: its lantern links are 10–17 µm long, so
    // rounding their world endpoints can change the turn by 0.172°.
    // A quarter degree there moves the tip less than 0.1 µm per link.
    let mut spring_angles = vec![None; rig.nodes.len()];
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        for spring in &rig.springs.springs {
            let degrees = match spring.name.as_deref() {
                Some("Hair") => 0.05,
                Some("lantern") => 0.25,
                _ => continue,
            };
            // The terminal joint supplies an endpoint and never turns.
            for pair in spring.joints.windows(2) {
                spring_angles[pair[0].node] = Some(degrees);
            }
        }
    }
    let expected = include_bytes!("../fixtures/character/option_e.bin");
    let mut words = expected
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut differences = 0;
    let mut peak = 0f32;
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

        // Native trig and quaternion arithmetic can round differently. Keep
        // selection exact and report even sub-tolerance float differences.
        let mut compare = |name: &str, values: &[f32], spring_angle: Option<f32>| {
            let mut chord_squared = 0.;
            for &value in values {
                let reference = f32::from_bits(words.next().expect("missing recorded channel"));
                if value.to_bits() != reference.to_bits() {
                    differences += 1;
                    let delta = value - reference;
                    peak = peak.max(delta.abs());
                    if spring_angle.is_some() {
                        chord_squared += delta * delta;
                    } else {
                        assert!(
                            delta.abs() < 0.0001,
                            "{name} at tick {i}: expected {reference}, got {value}"
                        );
                    }
                }
            }
            if let Some(limit) = spring_angle {
                // For unit quaternions the chord is 2 sin(angle / 4).
                let angle = 4. * (0.5 * chord_squared.sqrt()).asin().to_degrees();
                assert!(
                    angle < limit,
                    "{name} at tick {i}: {angle}° exceeds {limit}°"
                );
            }
        };
        compare("world position", &root.pos.to_array(), None);
        compare("heading", &[root.yaw], None);
        compare("support", &step.contacts.unwrap(), None);
        compare("upcoming support", &step.anticipated, None);
        compare(
            "world hips",
            &(root.pos + root.rotation() * step.hip).to_array(),
            None,
        );
        for leg in kaze.limbs {
            let (_, q, p) = pose
                .node_global(&rig, leg.tip, &mut work)
                .unwrap()
                .to_scale_rotation_translation();
            compare(
                "world ankle",
                &(root.pos + root.rotation() * p).to_array(),
                None,
            );
            compare(
                "world foot rotation",
                &(root.rotation() * q).to_array(),
                None,
            );
        }
        for (id, node) in pose.nodes.iter().enumerate() {
            compare("translation", &node.translation.to_array(), None);
            let name = rig.nodes[id].name.as_deref().unwrap_or("rotation");
            if spring_angles[id].is_some() {
                assert!(
                    node.rotation.is_normalized(),
                    "{name} at tick {i}: non-unit rotation {:?}",
                    node.rotation
                );
            }
            compare(name, &node.rotation.to_array(), spring_angles[id]);
            compare("scale", &node.scale.to_array(), None);
        }
        compare("morph", &pose.morph_weights, None);
    }
    assert_eq!(words.next(), None, "replay stopped early");
    let report = format!(
        "{} ticks, {transitions} transitions, {differences} non-identical floats, peak delta {peak}",
        path.len()
    );
    #[cfg(target_arch = "wasm32")]
    wasm_bindgen_test::console_log!("{report}");
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("{report}");
    // The recording was made in release mode on Apple Silicon.
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(debug_assertions)))]
    assert_eq!(differences, 0, "reference-platform release parity");
    Ok(())
}

// Start only with poses, ground roots, contacts and take boundaries.
// The independent comparison compiler calculated all 30 features and
// weights before quantising those inputs to f32. Rebuilding from the
// stored samples can differ slightly from that higher precision result.
#[wasm_bindgen_test::wasm_bindgen_test(unsupported = test)]
fn bake_matches_original_search_features() {
    bake_comparison().unwrap();
}

fn bake_comparison() -> Result<()> {
    const HEADER: usize = 30 * 4;
    const STRIDE: usize = 127 * 4;
    let mut rig = load_slice(include_bytes!("../fixtures/character/kaze.glb"))?.rig;
    let kaze = Kaze::new(&mut rig)?;
    let mut rows = &ORIGINAL[HEADER..];
    let mut takes = Vec::new();
    while !rows.is_empty() {
        let count = f32::from_le_bytes(rows[..4].try_into().unwrap()) as usize + 1;
        let (take, rest) = rows.split_at(count * STRIDE);
        rows = rest;
        let mut frames = Vec::with_capacity(count);
        let mut rotations = Vec::with_capacity(count * JOINTS.len());
        for row in take.chunks_exact(STRIDE) {
            let mut source = row[31 * 4..]
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()));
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
        takes.push(MotionTake::new(&frames, &rotations)?);
    }
    let baked = MotionDatabase::bake(&rig, &kaze.bones, kaze.feet(), &takes)?;
    let compare = |index: usize| {
        let features = |data: &[u8]| -> [f32; 30] {
            std::array::from_fn(|i| {
                let start = index + 4 * i;
                f32::from_le_bytes(data[start..start + 4].try_into().unwrap())
            })
        };
        for (j, (got, expected)) in features(&baked)
            .into_iter()
            .zip(features(ORIGINAL))
            .enumerate()
        {
            assert!(
                (got - expected).abs() < 0.0001,
                "feature {j} at byte {index}: expected {expected}, got {got}"
            );
        }
    };
    compare(0);
    for start in (HEADER..ORIGINAL.len()).step_by(STRIDE) {
        compare(start + 4);
    }
    // The full replay has its own debug test budget. Also run it on
    // newly prepared bytes in optimized builds to catch changes to what
    // the player actually sees, including channel order and take boundaries.
    #[cfg(not(debug_assertions))]
    compare_recording(&baked)?;
    Ok(())
}
