//! Player or NPC controls on flat ground. See docs/character-recipe.md.
use sgl_3d::{
    animation::{MotionRoot, biped},
    asset::load_slice,
    glam::Vec3,
};
use std::{env, fs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let rig = load_slice(&fs::read(args.next().ok_or("Expected target GLB")?)?)?.rig;
    let model = biped::Model::from_bytes(&fs::read(args.next().ok_or("Expected biped.sgbp")?)?)?;
    let mut player = biped::Controller::new(&model, &rig, MotionRoot::default())?;
    for tick in 0..720 {
        let speed = match tick {
            20..135 => 1.1,
            135..292 => 2.4,
            520..640 => 1.4,
            _ => 0.,
        };
        let direction = if tick < 520 { Vec3::Z } else { Vec3::NEG_Z };
        player.move_towards(direction, speed);
        player.set_crouch((65..116).contains(&tick));
        match tick {
            192 => player.jump()?,
            308 | 562 => player.perform("punch")?,
            396 => player.pivot()?,
            _ => {}
        }
        let step = player.tick(&rig, &())?;
        if tick % 60 == 59 {
            println!(
                "tick {tick} {:?}, travel {:.2} m, yaw {:.2}, support {:.2?}",
                step.source, step.root.pos.z, step.root.yaw, step.contacts
            );
        }
    }
    Ok(())
}
