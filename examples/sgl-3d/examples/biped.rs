//! Play a compiled strike and its recovery with two different inputs.
//! Setup and asset rights: crates/sgl-3d/docs/character-recipe.md.
#[path = "../../../scripts/motion_compiler/sgmt.rs"]
mod sgmt;

use sgl_3d::{animation::*, asset::load_slice, deformation::Rig, glam::Vec3};
use std::{env, fs, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Bind once. The compiler uses ankle-local probes. The runtime additionally
// needs the axes and width of the actual shoe for slopes and separation.
fn bind(
    rig: &Rig,
    recipe: &serde_json::Value,
    half_width: f32,
) -> Result<(Vec<usize>, [MotionFoot; 2])> {
    let names: Vec<String> = serde_json::from_value(recipe["joint_names"].clone())?;
    let joints = names
        .iter()
        .map(|name| {
            rig.node_index(name)
                .ok_or_else(|| format!("Missing or ambiguous joint {name}"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let ankles: [usize; 2] = serde_json::from_value(recipe["ankles"].clone())?;
    let axes: [[f32; 3]; 2] = serde_json::from_value(recipe["knee_axes"].clone())?;
    let sole: [[f32; 3]; 3] = serde_json::from_value(recipe["sole"].clone())?;
    let rest = Pose::rest(rig);
    let mut workspace = IkWorkspace::default();
    let mut foot = |side: usize| -> Result<MotionFoot> {
        let ankle = *joints.get(ankles[side]).ok_or("Missing ankle column")?;
        let knee = rig.nodes[ankle].parent.ok_or("Missing shin")?;
        let thigh = rig.nodes[knee].parent.ok_or("Missing thigh")?;
        // Both feet face model +Z at rest, even though the ankle axes differ
        // from the model axes. Use the measured shoe frame for turned-out feet.
        let (_, shoe_from_ankle, _) = rest
            .node_global(rig, ankle, &mut workspace)
            .ok_or("Invalid ankle transform")?
            .to_scale_rotation_translation();
        Ok(MotionFoot {
            leg: TwoBoneIk::new(thigh, knee, ankle),
            knee_axis: Vec3::from_array(axes[side]),
            ankle_from_shoe: shoe_from_ankle.inverse(),
            sole: sole.map(|v| shoe_from_ankle * Vec3::from_array(v)),
            half_width,
            margin: 0.003,
        })
    };
    let feet = [foot(0)?, foot(1)?];
    Ok((joints, feet))
}

// During this recovery one boot carries the body while the other swings
// through. Hand the stride back just before the free boot lands.
fn stepping_out(step: &MotionStep) -> bool {
    step.contacts.is_some_and(|support| {
        (0..2).any(|i| support[i] < 0.32 && support[1 - i] > 0.65 && step.anticipated[i] > 0.65)
    })
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let rig = load_slice(&fs::read(args.next().ok_or("Expected target GLB")?)?)?.rig;
    let dir = PathBuf::from(args.next().ok_or("Expected motion directory")?);
    let half_width = args
        .next()
        .ok_or("Expected shoe half-width in metres")?
        .to_string_lossy()
        .parse()?;
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("provenance.json"))?)?;
    let (joints, feet) = bind(&rig, &record["recipe"], half_width)?;
    let db = MotionDatabase::from_bytes(&fs::read(dir.join("locomotion.sgmm"))?, joints.len())?;
    let model = MotionTransitionModel::from_bytes(&fs::read(dir.join("transition.sgtn"))?)?;
    let strike = sgmt::action(&fs::read(dir.join("strike.sgmt"))?, joints.len())?;
    let recovery = sgmt::action(&fs::read(dir.join("recover.sgmt"))?, joints.len())?;

    for (label, direction) in [("settle", Vec3::ZERO), ("walk", Vec3::Z)] {
        let mut root = MotionRoot::default();
        let mut intent = MotionIntent::new(root.yaw);
        let mut actor =
            CharacterAnimator::new(&db, &rig, &joints, feet)?.with_transition_model(&model)?;
        actor.set_adaptation(MotionAdaptation {
            terrain: 1.,
            stride: 0.8,
            orientation: 0.8,
            slope: 1.,
        });

        // Start both trials from the same moving body. One tick is 1/60 s.
        for _ in 0..90 {
            let path = intent.update(root, Vec3::Z, 1.2, None);
            root = actor.tick(&rig, root, path, &mut ())?.root;
        }
        for (phase, take, input) in [
            ("strike", &strike, Vec3::ZERO),
            ("recover", &recovery, direction),
        ] {
            actor.play(take)?;
            loop {
                let path = intent.update(root, input, 1.2, None);
                let step = actor.tick(&rig, root, path, &mut ())?;
                root = step.root;
                let MotionSource::Action { frame, last } = step.source else {
                    return Err("Action ended unexpectedly".into());
                };
                let resume = input != Vec3::ZERO && stepping_out(&step);
                if last || resume {
                    let pelvis = actor
                        .pose()
                        .node_global(&rig, joints[0], &mut IkWorkspace::default())
                        .ok_or("Missing solved pelvis")?;
                    println!(
                        "{label} {phase} frame {frame}, hip above root {:.3} m, support {:.3?}",
                        pelvis.w_axis.y, step.contacts
                    );
                    if resume {
                        actor.cancel_action();
                    }
                    break;
                }
            }
        }
        let exit = root.pos;
        for _ in 0..60 {
            let path = intent.update(root, direction, 1.2, None);
            root = actor.tick(&rig, root, path, &mut ())?.root;
            // A game now stores actor.pose() and root for render interpolation.
        }
        println!(
            "{label} travel in the next second {:.3} m",
            root.pos.distance(exit)
        );
    }
    Ok(())
}
